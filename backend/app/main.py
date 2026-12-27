"""ChurnPulse FastAPI application — orchestrating LSTM, Hybrid RAG, and Gemini."""

from __future__ import annotations

import csv
import io
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import BACKEND_DIR, get_settings
from app.database import check_db_health, get_db
from app.ml.preprocessing import summarize_behavior_drivers
from app.rag.chunking import SentenceTransformerEmbedder, chunk_ticket
from app.rag.playbook import generate_retention_playbook, verify_playbook_grounding
from app.rag.retriever import HybridRetriever, _format_pgvector
from app.schemas import (
    CustomerDetailResponse,
    CustomerListResponse,
    CustomerSummary,
    EventIngestRequest,
    EventIngestResponse,
    EventPointOut,
    GroundingReportOut,
    HealthResponse,
    PlaybookRequest,
    PlaybookResponse,
    PortfolioOverviewResponse,
    PredictResponse,
    RetrievedEvidenceOut,
    TicketIngestRequest,
    TicketIngestResponse,
    TicketOut,
)

DEFAULT_PLAYBOOK_QUERY = (
    "cancellation OR cancel OR renewal OR competitor OR billing OR error OR "
    "outage OR timeout OR failed OR escalation OR NPS OR complaint OR "
    "blocked OR migration OR termination"
)


def _create_predictor():
    from app.ml.predictor import ChurnPredictor

    return ChurnPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        app.state.predictor = _create_predictor()
    except Exception:
        app.state.predictor = None

    embedder = SentenceTransformerEmbedder(model_name=settings.embedding_model)
    app.state.embedder = embedder
    app.state.retriever = HybridRetriever(embedder=embedder, rrf_k=settings.rrf_k)
    yield


app = FastAPI(
    title="ChurnPulse API",
    description=(
        "Hybrid LSTM Time-Series Forecasting & PostgreSQL pgvector RAG "
        "Retention Engine."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

_settings = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _ensure_customer_exists(db: Session, customer_id: str) -> dict[str, Any]:
    row = (
        db.execute(
            text(
                "SELECT customer_id, plan_tier, tenure_months, monthly_revenue "
                "FROM customers WHERE customer_id = :cid"
            ),
            {"cid": customer_id},
        )
        .mappings()
        .first()
    )
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")
    return dict(row)


def _load_customer_events_df(db: Session, customer_id: str) -> pd.DataFrame:
    rows = (
        db.execute(
            text(
                """
                SELECT customer_id, event_date, logins, session_duration,
                       orders, cart_drops, tickets_opened
                FROM customer_events
                WHERE customer_id = :cid
                ORDER BY event_date ASC
                """
            ),
            {"cid": customer_id},
        )
        .mappings()
        .all()
    )
    if not rows:
        return pd.DataFrame(
            columns=[
                "customer_id",
                "event_date",
                "logins",
                "session_duration",
                "orders",
                "cart_drops",
                "tickets_opened",
            ]
        )
    return pd.DataFrame([dict(r) for r in rows])


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    settings = get_settings()
    db_status = check_db_health()
    predictor = getattr(request.app.state, "predictor", None)
    lstm_ready = bool(predictor and predictor.is_ready)
    overall = "ok" if db_status.get("connected") and db_status.get("pgvector_enabled") else "degraded"
    return HealthResponse(
        status=overall,  # type: ignore[arg-type]
        database=db_status,
        lstm_model_ready=lstm_ready,
        lstm_model_path=str(settings.resolved_model_path),
        embedding_model=settings.embedding_model,
        gemini_configured=bool(settings.gemini_api_key),
    )


def _upsert_events(db: Session, records: list[dict[str, Any]]) -> EventIngestResponse:
    if not records:
        raise HTTPException(status_code=400, detail="No event rows provided.")
    unique_cids = sorted({str(r["customer_id"]) for r in records})
    existing = set(
        db.execute(
            text("SELECT customer_id FROM customers WHERE customer_id = ANY(:cids)"),
            {"cids": unique_cids},
        ).scalars().all()
    )
    missing = [cid for cid in unique_cids if cid not in existing]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown customer_id(s): {', '.join(missing[:10])}",
        )

    stmt = text(
        """
        INSERT INTO customer_events
            (customer_id, event_date, logins, session_duration, orders, cart_drops, tickets_opened)
        VALUES
            (:customer_id, :event_date, :logins, :session_duration, :orders, :cart_drops, :tickets_opened)
        ON CONFLICT (customer_id, event_date) DO UPDATE SET
            logins = EXCLUDED.logins,
            session_duration = EXCLUDED.session_duration,
            orders = EXCLUDED.orders,
            cart_drops = EXCLUDED.cart_drops,
            tickets_opened = EXCLUDED.tickets_opened
        """
    )
    db.execute(stmt, records)
    db.commit()
    return EventIngestResponse(
        rows_ingested=len(records),
        customers_affected=len(unique_cids),
    )


@app.post("/api/ingest/events", response_model=EventIngestResponse)
async def ingest_events(
    request: Request,
    file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
) -> EventIngestResponse:
    """Validate and upsert sequential customer activity logs (JSON or CSV upload)."""
    if file is not None:
        raw_bytes = await file.read()
        try:
            text_data = raw_bytes.decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text_data))
            parsed = [
                {
                    "customer_id": row["customer_id"].strip(),
                    "event_date": row["event_date"].strip(),
                    "logins": int(row["logins"]),
                    "session_duration": float(row["session_duration"]),
                    "orders": int(row["orders"]),
                    "cart_drops": int(row["cart_drops"]),
                    "tickets_opened": int(row["tickets_opened"]),
                }
                for row in reader
                if row.get("customer_id")
            ]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV events file: {exc}") from exc
        return _upsert_events(db, parsed)

    try:
        body = await request.json()
        payload = EventIngestRequest.model_validate(body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON events payload: {exc}") from exc

    records = [item.model_dump() for item in payload.events]
    return _upsert_events(db, records)


def _upsert_and_index_tickets(
    db: Session,
    embedder: Any,
    records: list[dict[str, Any]],
) -> TicketIngestResponse:
    if not records:
        raise HTTPException(status_code=400, detail="No ticket rows provided.")

    unique_cids = sorted({str(r["customer_id"]) for r in records})
    existing = set(
        db.execute(
            text("SELECT customer_id FROM customers WHERE customer_id = ANY(:cids)"),
            {"cids": unique_cids},
        ).scalars().all()
    )
    missing = [cid for cid in unique_cids if cid not in existing]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown customer_id(s): {', '.join(missing[:10])}",
        )

    now = datetime.now(timezone.utc)
    normalized = [
        {
            "ticket_id": str(r["ticket_id"]),
            "customer_id": str(r["customer_id"]),
            "created_at": r.get("created_at") or now,
            "raw_text": str(r["raw_text"]),
            "category": str(r.get("category") or "General"),
        }
        for r in records
    ]

    all_chunks = []
    for rec in normalized:
        all_chunks.extend(
            chunk_ticket(
                ticket_id=rec["ticket_id"],
                customer_id=rec["customer_id"],
                raw_text=rec["raw_text"],
                category=rec["category"],
            )
        )

    ticket_vecs = embedder.embed_texts([f"{r['category']}: {r['raw_text']}" for r in normalized])
    chunk_vecs = embedder.embed_texts([f"{c.category}: {c.chunk_text}" for c in all_chunks])

    db.execute(
        text(
            """
            INSERT INTO support_tickets (ticket_id, customer_id, created_at, raw_text, category, embedding)
            VALUES (:ticket_id, :customer_id, :created_at, :raw_text, :category, CAST(:vec AS vector))
            ON CONFLICT (ticket_id) DO UPDATE SET
                customer_id = EXCLUDED.customer_id,
                created_at = EXCLUDED.created_at,
                raw_text = EXCLUDED.raw_text,
                category = EXCLUDED.category,
                embedding = EXCLUDED.embedding
            """
        ),
        [{**r, "vec": _format_pgvector(v)} for r, v in zip(normalized, ticket_vecs)],
    )

    ticket_ids = [r["ticket_id"] for r in normalized]
    db.execute(
        text("DELETE FROM ticket_chunks WHERE ticket_id = ANY(:tids)"),
        {"tids": ticket_ids},
    )
    if all_chunks:
        db.execute(
            text(
                """
                INSERT INTO ticket_chunks
                    (ticket_id, customer_id, chunk_index, chunk_text, category, embedding)
                VALUES
                    (:ticket_id, :customer_id, :chunk_index, :chunk_text, :category, CAST(:vec AS vector))
                """
            ),
            [
                {
                    "ticket_id": c.ticket_id,
                    "customer_id": c.customer_id,
                    "chunk_index": c.chunk_index,
                    "chunk_text": c.chunk_text,
                    "category": c.category,
                    "vec": _format_pgvector(v),
                }
                for c, v in zip(all_chunks, chunk_vecs)
            ],
        )

    db.commit()
    return TicketIngestResponse(
        tickets_ingested=len(normalized),
        chunks_indexed=len(all_chunks),
    )


@app.post("/api/ingest/tickets", response_model=TicketIngestResponse)
async def ingest_tickets(
    request: Request,
    file: UploadFile | None = File(default=None),
    db: Session = Depends(get_db),
) -> TicketIngestResponse:
    """Chunk, embed (all-MiniLM-L6-v2), and index support tickets into pgvector."""
    embedder = request.app.state.embedder
    if file is not None:
        raw_bytes = await file.read()
        try:
            reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8-sig")))
            parsed = [
                {
                    "ticket_id": row["ticket_id"].strip(),
                    "customer_id": row["customer_id"].strip(),
                    "created_at": row.get("created_at") or None,
                    "raw_text": row["raw_text"].strip(),
                    "category": (row.get("category") or "General").strip(),
                }
                for row in reader
                if row.get("ticket_id") and row.get("raw_text")
            ]
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV tickets file: {exc}") from exc
        return _upsert_and_index_tickets(db, embedder, parsed)

    try:
        body = await request.json()
        payload = TicketIngestRequest.model_validate(body)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid JSON tickets payload: {exc}") from exc

    records = [item.model_dump() for item in payload.tickets]
    return _upsert_and_index_tickets(db, embedder, records)


@app.get("/api/customers/{customer_id}/predict", response_model=PredictResponse)
def predict_customer_churn(
    customer_id: str,
    request: Request,
    db: Session = Depends(get_db),
) -> PredictResponse:
    """Build recent sliding-window tensor, run 2-layer LSTM, and persist prediction."""
    _ensure_customer_exists(db, customer_id)
    predictor = getattr(request.app.state, "predictor", None)
    if predictor is None or not predictor.is_ready:
        raise HTTPException(
            status_code=503,
            detail="LSTM model artifacts are not loaded. Run backend/scripts/train_lstm.py first.",
        )

    events_df = _load_customer_events_df(db, customer_id)
    if events_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No sequential events found for customer '{customer_id}'.",
        )

    result = predictor.predict_events(events_df)
    now = datetime.now(timezone.utc)
    db.execute(
        text(
            """
            INSERT INTO churn_predictions (customer_id, predicted_at, churn_probability, risk_tier)
            VALUES (:cid, :ts, :prob, :tier)
            """
        ),
        {
            "cid": customer_id,
            "ts": now,
            "prob": result["churn_probability"],
            "tier": result["risk_tier"],
        },
    )
    db.commit()

    return PredictResponse(
        customer_id=customer_id,
        churn_probability=result["churn_probability"],
        risk_tier=result["risk_tier"],
        window_days=result["window_days"],
        events_used=result["events_used"],
        behavior_drivers=result["behavior_drivers"],
        predicted_at=now,
    )


@app.post("/api/customers/{customer_id}/playbook", response_model=PlaybookResponse)
def generate_customer_playbook(
    customer_id: str,
    payload: PlaybookRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> PlaybookResponse:
    """Execute Hybrid RAG over account tickets and synthesize a cited retention playbook."""
    customer = _ensure_customer_exists(db, customer_id)
    events_df = _load_customer_events_df(db, customer_id)

    predictor = getattr(request.app.state, "predictor", None)
    if predictor is not None and predictor.is_ready and not events_df.empty:
        pred = predictor.predict_events(events_df)
        churn_prob = float(pred["churn_probability"])
        risk_tier = str(pred["risk_tier"])
        drivers = pred["behavior_drivers"]
    else:
        # Fallback to latest stored prediction if predictor isn't mounted (e.g. partial setup)
        stored = (
            db.execute(
                text(
                    """
                    SELECT churn_probability, risk_tier
                    FROM churn_predictions
                    WHERE customer_id = :cid
                    ORDER BY predicted_at DESC
                    LIMIT 1
                    """
                ),
                {"cid": customer_id},
            )
            .mappings()
            .first()
        )
        if stored is None:
            raise HTTPException(
                status_code=503,
                detail="No LSTM predictor loaded and no prior prediction stored for this customer.",
            )
        churn_prob = float(stored["churn_probability"])
        risk_tier = str(stored["risk_tier"])
        drivers = summarize_behavior_drivers(events_df) if not events_df.empty else {}

    query = (payload.query or "").strip() or DEFAULT_PLAYBOOK_QUERY
    retriever: HybridRetriever = request.app.state.retriever
    evidence = retriever.retrieve(
        db=db,
        query=query,
        customer_id=customer_id,
        top_k=payload.top_k,
        mode=payload.retrieval_mode,
    )

    playbook = generate_retention_playbook(
        customer_id=customer_id,
        plan_tier=customer["plan_tier"],
        monthly_revenue=float(customer["monthly_revenue"]),
        churn_probability=churn_prob,
        risk_tier=risk_tier,
        behavior_drivers=drivers,
        retrieved_chunks=evidence,
    )
    grounding = verify_playbook_grounding(playbook, evidence)

    db.execute(
        text(
            """
            INSERT INTO churn_predictions
                (customer_id, predicted_at, churn_probability, risk_tier, playbook_json)
            VALUES
                (:cid, :ts, :prob, :tier, CAST(:playbook AS jsonb))
            """
        ),
        {
            "cid": customer_id,
            "ts": datetime.now(timezone.utc),
            "prob": churn_prob,
            "tier": risk_tier,
            "playbook": json.dumps(playbook.model_dump()),
        },
    )
    db.commit()

    return PlaybookResponse(
        customer_id=customer_id,
        retrieval_query=query,
        retrieval_mode=payload.retrieval_mode,
        churn_probability=churn_prob,
        risk_tier=risk_tier,  # type: ignore[arg-type]
        behavior_drivers=drivers,
        evidence=[RetrievedEvidenceOut(**e.to_dict()) for e in evidence],
        playbook=playbook,
        grounding_report=GroundingReportOut(**grounding),
    )


@app.get("/api/customers", response_model=CustomerListResponse)
def list_customers(
    risk_tier: str | None = Query(default=None),
    plan_tier: str | None = Query(default=None),
    search: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=300),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> CustomerListResponse:
    """List customers enriched with latest prediction and ticket count."""
    conditions: list[str] = []
    params: dict[str, Any] = {"limit": limit, "offset": offset}

    if plan_tier:
        conditions.append("c.plan_tier = :plan_tier")
        params["plan_tier"] = plan_tier
    if risk_tier:
        conditions.append("lp.risk_tier = :risk_tier")
        params["risk_tier"] = risk_tier
    if search:
        conditions.append("c.customer_id ILIKE :search")
        params["search"] = f"%{search.strip()}%"

    where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
    base_cte = """
        WITH latest_pred AS (
            SELECT DISTINCT ON (customer_id)
                customer_id, churn_probability, risk_tier, predicted_at,
                (playbook_json IS NOT NULL) AS has_playbook
            FROM churn_predictions
            ORDER BY customer_id, predicted_at DESC
        ),
        ticket_counts AS (
            SELECT customer_id, COUNT(*)::int AS ticket_count
            FROM support_tickets
            GROUP BY customer_id
        )
    """
    total = int(
        db.execute(
            text(
                f"""
                {base_cte}
                SELECT COUNT(*)
                FROM customers c
                LEFT JOIN latest_pred lp ON lp.customer_id = c.customer_id
                {where_sql}
                """
            ),
            params,
        ).scalar()
        or 0
    )

    rows = (
        db.execute(
            text(
                f"""
                {base_cte}
                SELECT
                    c.customer_id,
                    c.plan_tier,
                    c.tenure_months,
                    c.monthly_revenue::float AS monthly_revenue,
                    lp.churn_probability,
                    lp.risk_tier,
                    lp.predicted_at,
                    COALESCE(tc.ticket_count, 0) AS ticket_count,
                    COALESCE(lp.has_playbook, FALSE) AS has_playbook
                FROM customers c
                LEFT JOIN latest_pred lp ON lp.customer_id = c.customer_id
                LEFT JOIN ticket_counts tc ON tc.customer_id = c.customer_id
                {where_sql}
                ORDER BY lp.churn_probability DESC NULLS LAST, c.monthly_revenue DESC
                LIMIT :limit OFFSET :offset
                """
            ),
            params,
        )
        .mappings()
        .all()
    )

    return CustomerListResponse(
        total=total,
        items=[CustomerSummary(**dict(r)) for r in rows],
    )


@app.get("/api/customers/{customer_id}", response_model=CustomerDetailResponse)
def get_customer_detail(
    customer_id: str,
    db: Session = Depends(get_db),
) -> CustomerDetailResponse:
    """Return full account detail: events timeline, tickets, and latest prediction/playbook."""
    customer = _ensure_customer_exists(db, customer_id)
    events_df = _load_customer_events_df(db, customer_id)

    ticket_rows = (
        db.execute(
            text(
                """
                SELECT ticket_id, customer_id, created_at, raw_text, category
                FROM support_tickets
                WHERE customer_id = :cid
                ORDER BY created_at DESC
                """
            ),
            {"cid": customer_id},
        )
        .mappings()
        .all()
    )

    latest_pred = (
        db.execute(
            text(
                """
                SELECT churn_probability, risk_tier, predicted_at, playbook_json
                FROM churn_predictions
                WHERE customer_id = :cid
                ORDER BY predicted_at DESC
                LIMIT 1
                """
            ),
            {"cid": customer_id},
        )
        .mappings()
        .first()
    )

    events_out = [
        EventPointOut(**row)
        for row in events_df.to_dict(orient="records")
    ]
    drivers = summarize_behavior_drivers(events_df) if not events_df.empty else {}

    return CustomerDetailResponse(
        customer_id=customer["customer_id"],
        plan_tier=customer["plan_tier"],
        tenure_months=int(customer["tenure_months"]),
        monthly_revenue=float(customer["monthly_revenue"]),
        churn_probability=float(latest_pred["churn_probability"]) if latest_pred else None,
        risk_tier=str(latest_pred["risk_tier"]) if latest_pred else None,
        predicted_at=latest_pred["predicted_at"] if latest_pred else None,
        playbook=latest_pred["playbook_json"] if latest_pred else None,
        events=events_out,
        tickets=[TicketOut(**dict(r)) for r in ticket_rows],
        behavior_drivers=drivers,
    )


@app.get("/api/metrics/overview", response_model=PortfolioOverviewResponse)
def portfolio_overview(db: Session = Depends(get_db)) -> PortfolioOverviewResponse:
    """Aggregate portfolio risk KPIs and expose saved LSTM test evaluation metrics."""
    row = (
        db.execute(
            text(
                """
                WITH latest_pred AS (
                    SELECT DISTINCT ON (customer_id)
                        customer_id, churn_probability, risk_tier
                    FROM churn_predictions
                    ORDER BY customer_id, predicted_at DESC
                )
                SELECT
                    COUNT(*)::int AS total_customers,
                    COUNT(lp.customer_id)::int AS scored_customers,
                    COUNT(*) FILTER (WHERE lp.risk_tier = 'High')::int AS high_risk_count,
                    COUNT(*) FILTER (WHERE lp.risk_tier = 'Medium')::int AS medium_risk_count,
                    COUNT(*) FILTER (WHERE lp.risk_tier = 'Low')::int AS low_risk_count,
                    COALESCE(SUM(c.monthly_revenue) FILTER (WHERE lp.risk_tier = 'High'), 0)::float AS mrr_at_risk,
                    COALESCE(AVG(lp.churn_probability), 0)::float AS avg_churn_probability
                FROM customers c
                LEFT JOIN latest_pred lp ON lp.customer_id = c.customer_id
                """
            )
        )
        .mappings()
        .one()
    )

    total_tickets = int(db.execute(text("SELECT COUNT(*) FROM support_tickets")).scalar() or 0)
    total_chunks = int(db.execute(text("SELECT COUNT(*) FROM ticket_chunks")).scalar() or 0)

    plan_rows = (
        db.execute(
            text(
                """
                WITH latest_pred AS (
                    SELECT DISTINCT ON (customer_id)
                        customer_id, churn_probability, risk_tier
                    FROM churn_predictions
                    ORDER BY customer_id, predicted_at DESC
                )
                SELECT
                    c.plan_tier,
                    COUNT(*)::int AS accounts,
                    COUNT(*) FILTER (WHERE lp.risk_tier = 'High')::int AS high_risk,
                    COALESCE(AVG(lp.churn_probability), 0)::float AS avg_prob
                FROM customers c
                LEFT JOIN latest_pred lp ON lp.customer_id = c.customer_id
                GROUP BY c.plan_tier
                ORDER BY accounts DESC
                """
            )
        )
        .mappings()
        .all()
    )

    metrics_path = BACKEND_DIR / "artifacts" / "lstm_metrics.json"
    lstm_metrics: dict[str, Any] | None = None
    if metrics_path.exists():
        lstm_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

    return PortfolioOverviewResponse(
        total_customers=row["total_customers"],
        scored_customers=row["scored_customers"],
        high_risk_count=row["high_risk_count"],
        medium_risk_count=row["medium_risk_count"],
        low_risk_count=row["low_risk_count"],
        mrr_at_risk=round(float(row["mrr_at_risk"]), 2),
        avg_churn_probability=round(float(row["avg_churn_probability"]), 4),
        total_tickets=total_tickets,
        total_chunks=total_chunks,
        risk_distribution=[
            {"name": "High Risk", "count": row["high_risk_count"], "color": "#e11d48"},
            {"name": "Medium Risk", "count": row["medium_risk_count"], "color": "#d97706"},
            {"name": "Low Risk", "count": row["low_risk_count"], "color": "#0f766e"},
        ],
        plan_breakdown=[
            {
                "plan_tier": p["plan_tier"],
                "accounts": p["accounts"],
                "high_risk": p["high_risk"],
                "avg_prob": round(float(p["avg_prob"]), 3),
            }
            for p in plan_rows
        ],
        lstm_metrics=lstm_metrics,
    )

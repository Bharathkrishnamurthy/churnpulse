"""One-shot idempotent bootstrap script for Docker / local PostgreSQL startup.

Steps:
1. Wait for PostgreSQL + pgvector readiness
2. Generate synthetic CSV dataset if missing
3. Apply schema.sql & seed relational tables
4. Train 2-layer PyTorch LSTM if model artifact is missing
5. Chunk & embed support tickets into pgvector if ticket_chunks is empty
6. Pre-score all customers into churn_predictions so the dashboard is populated
"""

from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.database import check_db_health, get_engine, init_schema  # noqa: E402


def wait_for_db(max_attempts: int = 30, delay_sec: float = 2.0) -> None:
    for attempt in range(1, max_attempts + 1):
        status = check_db_health()
        if status.get("connected") and status.get("pgvector_enabled"):
            print(f"[bootstrap] DB + pgvector {status.get('pgvector_version')} ready.")
            return
        print(f"[bootstrap] Waiting for DB ({attempt}/{max_attempts})...")
        time.sleep(delay_sec)
    raise RuntimeError("PostgreSQL + pgvector did not become ready in time.")


def pre_score_all_customers() -> int:
    from app.ml.predictor import ChurnPredictor

    predictor = ChurnPredictor()
    if not predictor.is_ready:
        print("[bootstrap] LSTM model not ready; skipping pre-scoring.")
        return 0

    engine = get_engine()
    with engine.connect() as conn:
        existing = int(conn.execute(text("SELECT COUNT(*) FROM churn_predictions")).scalar() or 0)
        if existing > 0:
            print(f"[bootstrap] churn_predictions already populated ({existing} rows).")
            return 0
        cids = list(conn.execute(text("SELECT customer_id FROM customers ORDER BY customer_id")).scalars().all())
        events_rows = (
            conn.execute(
                text(
                    """
                    SELECT customer_id, event_date, logins, session_duration,
                           orders, cart_drops, tickets_opened
                    FROM customer_events
                    ORDER BY customer_id, event_date
                    """
                )
            )
            .mappings()
            .all()
        )

    events_df = pd.DataFrame([dict(r) for r in events_rows])
    grouped = {cid: grp for cid, grp in events_df.groupby("customer_id", sort=False)}
    now = datetime.now(timezone.utc)
    records = []
    for cid in cids:
        grp = grouped.get(cid)
        if grp is None or grp.empty:
            continue
        res = predictor.predict_events(grp)
        records.append(
            {
                "cid": cid,
                "ts": now,
                "prob": res["churn_probability"],
                "tier": res["risk_tier"],
            }
        )

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO churn_predictions (customer_id, predicted_at, churn_probability, risk_tier)
                VALUES (:cid, :ts, :prob, :tier)
                """
            ),
            records,
        )
    print(f"[bootstrap] Pre-scored {len(records)} customers.")
    return len(records)


def main() -> None:
    settings = get_settings()
    data_dir = BACKEND_DIR / "data"
    artifacts_dir = BACKEND_DIR / "artifacts"

    wait_for_db()
    init_schema()

    if not (data_dir / "customers.csv").exists():
        print("[bootstrap] Generating synthetic ChurnPulse dataset...")
        from scripts.generate_data import generate_dataset

        print(generate_dataset(out_dir=data_dir))

    engine = get_engine()
    with engine.connect() as conn:
        cust_count = int(conn.execute(text("SELECT COUNT(*) FROM customers")).scalar() or 0)
    if cust_count == 0:
        print("[bootstrap] Seeding PostgreSQL tables...")
        from scripts.seed_db import seed_database

        print(seed_database(data_dir=data_dir, apply_schema=False))
    else:
        print(f"[bootstrap] customers already seeded ({cust_count} rows).")

    if not settings.resolved_model_path.exists() or not settings.resolved_scaler_path.exists():
        print("[bootstrap] Training 2-layer PyTorch LSTM model...")
        from scripts.train_lstm import train_pipeline

        report = train_pipeline(data_dir=data_dir, artifacts_dir=artifacts_dir)
        print("[bootstrap] LSTM test_metrics:", report["test_metrics"])
    else:
        print("[bootstrap] LSTM artifacts already exist.")

    with engine.connect() as conn:
        chunk_count = int(conn.execute(text("SELECT COUNT(*) FROM ticket_chunks")).scalar() or 0)
    if chunk_count == 0:
        print("[bootstrap] Chunking & embedding support tickets into pgvector...")
        from scripts.index_tickets import index_all_tickets

        print(index_all_tickets())
    else:
        print(f"[bootstrap] ticket_chunks already indexed ({chunk_count} chunks).")

    pre_score_all_customers()
    print("[bootstrap] ChurnPulse bootstrap complete.")


if __name__ == "__main__":
    main()

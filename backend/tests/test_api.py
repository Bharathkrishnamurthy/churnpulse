"""Phase 4 FastAPI route tests (run inside Docker Linux container via pytest)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app import main  # noqa: E402
from app.database import get_db  # noqa: E402
from app.rag.retriever import RetrievedChunk  # noqa: E402


class _FakeMappingsResult:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def mappings(self) -> "_FakeMappingsResult":
        return self

    def all(self) -> list[dict[str, Any]]:
        return self._rows

    def first(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None

    def one(self) -> dict[str, Any]:
        return self._rows[0]

    def scalar(self) -> Any:
        return next(iter(self._rows[0].values())) if self._rows else 0

    def scalars(self) -> "_FakeMappingsResult":
        return self


def _fake_db_session():
    session = MagicMock()

    def _exec(stmt, params=None):
        q = str(stmt)
        if "FROM customers WHERE customer_id" in q:
            cid = (params or {}).get("cid")
            if cid == "CUST-0001":
                return _FakeMappingsResult(
                    [
                        {
                            "customer_id": "CUST-0001",
                            "plan_tier": "Enterprise",
                            "tenure_months": 14,
                            "monthly_revenue": 2400.0,
                        }
                    ]
                )
            return _FakeMappingsResult([])
        if "FROM customer_events" in q:
            return _FakeMappingsResult(
                [
                    {
                        "customer_id": "CUST-0001",
                        "event_date": "2026-12-19",
                        "logins": 2,
                        "session_duration": 8.0,
                        "orders": 0,
                        "cart_drops": 4,
                        "tickets_opened": 1,
                    },
                    {
                        "customer_id": "CUST-0001",
                        "event_date": "2026-12-20",
                        "logins": 1,
                        "session_duration": 5.5,
                        "orders": 0,
                        "cart_drops": 5,
                        "tickets_opened": 1,
                    },
                ]
            )
        return _FakeMappingsResult([])

    session.execute.side_effect = _exec
    yield session


def test_health_and_predict_and_playbook(monkeypatch) -> None:
    monkeypatch.setattr(
        main,
        "check_db_health",
        lambda: {"connected": True, "pgvector_enabled": True, "pgvector_version": "0.8.0"},
    )
    fake_predictor = MagicMock()
    fake_predictor.is_ready = True
    fake_predictor.predict_events.return_value = {
        "churn_probability": 0.87,
        "risk_tier": "High",
        "window_days": 30,
        "events_used": 2,
        "behavior_drivers": {
            "logins": {"prior_avg": 8.0, "recent_7d_avg": 1.5, "pct_change": -81.2}
        },
    }

    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = [
        RetrievedChunk(
            chunk_id=1,
            ticket_id="TKT-00001",
            customer_id="CUST-0001",
            chunk_index=0,
            chunk_text="WebhookSync failed with timeout ERR-5042 on Enterprise workspace.",
            category="Reliability",
            dense_rank=1,
            fts_rank=1,
            dense_score=0.89,
            fts_score=0.64,
            rrf_score=0.032787,
        )
    ]

    main.app.dependency_overrides[get_db] = _fake_db_session
    main.app.state.predictor = fake_predictor
    main.app.state.retriever = fake_retriever
    try:
        client = TestClient(main.app)

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["lstm_model_ready"] is True

        r_pred = client.get("/api/customers/CUST-0001/predict")
        assert r_pred.status_code == 200
        assert r_pred.json()["risk_tier"] == "High"
        assert r_pred.json()["churn_probability"] == 0.87

        r_missing = client.get("/api/customers/NOPE-9999/predict")
        assert r_missing.status_code == 404

        r_pb = client.post(
            "/api/customers/CUST-0001/playbook",
            json={"query": "ERR-5042", "top_k": 3, "retrieval_mode": "hybrid"},
        )
        assert r_pb.status_code == 200
        body = r_pb.json()
        assert body["grounding_report"]["grounding_rate"] == 1.0
        assert body["evidence"][0]["ticket_id"] == "TKT-00001"
        assert "ERR-5042" in body["playbook"]["actions"][0]["action_title"]
    finally:
        main.app.dependency_overrides.clear()

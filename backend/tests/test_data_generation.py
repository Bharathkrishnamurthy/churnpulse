"""Phase 1 tests: verify schema definition and synthetic dataset quality."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from scripts.generate_data import generate_dataset  # noqa: E402


def test_schema_contains_required_tables_and_indexes() -> None:
    schema_sql = (BACKEND_DIR / "db" / "schema.sql").read_text(encoding="utf-8")
    for token in [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        "CREATE TABLE IF NOT EXISTS customers",
        "CREATE TABLE IF NOT EXISTS customer_events",
        "CREATE TABLE IF NOT EXISTS support_tickets",
        "CREATE TABLE IF NOT EXISTS ticket_chunks",
        "CREATE TABLE IF NOT EXISTS churn_predictions",
        "VECTOR(384)",
        "USING hnsw",
        "USING gin (search_tsv)",
        "vector_cosine_ops",
    ]:
        assert token in schema_sql, f"Missing expected schema clause: {token}"


def test_generate_dataset_shapes_and_signals(tmp_path: Path) -> None:
    stats = generate_dataset(n_customers=60, n_days=40, seed=7, out_dir=tmp_path)
    assert stats["customers"] == 60
    assert stats["events"] == 60 * 40
    assert 0 < stats["churned"] < 60
    assert stats["tickets"] >= 60

    customers = pd.read_csv(tmp_path / "customers.csv")
    events = pd.read_csv(tmp_path / "customer_events.csv")
    tickets = pd.read_csv(tmp_path / "support_tickets.csv")
    labels = pd.read_csv(tmp_path / "customer_labels.csv")

    assert list(customers.columns) == [
        "customer_id",
        "plan_tier",
        "tenure_months",
        "monthly_revenue",
    ]
    assert list(events.columns) == [
        "customer_id",
        "event_date",
        "logins",
        "session_duration",
        "orders",
        "cart_drops",
        "tickets_opened",
    ]
    assert list(tickets.columns) == [
        "ticket_id",
        "customer_id",
        "created_at",
        "raw_text",
        "category",
    ]

    assert not customers.isna().any().any()
    assert not events.isna().any().any()
    assert not tickets.isna().any().any()

    # Verify late-window logins drop meaningfully for churners vs retained accounts
    merged = events.merge(labels, on="customer_id")
    recent_dates = sorted(events["event_date"].unique())[-10:]
    recent = merged[merged["event_date"].isin(recent_dates)]
    mean_logins = recent.groupby("churned")["logins"].mean()
    assert mean_logins[1] < mean_logins[0]

    # Verify exact codes & multi-paragraph tickets exist for Hybrid RAG & chunking
    all_text = "\n".join(tickets["raw_text"].tolist())
    assert "INV-2026-" in all_text
    assert "\n\n" in all_text
    assert any(code in all_text for code in ["ERR-5042", "PAY-402-DECLINED", "ERR-SSO-403"])

    eval_queries = json.loads((tmp_path / "eval_queries.json").read_text(encoding="utf-8"))
    assert len(eval_queries) >= 5
    assert all(len(q["relevant_ticket_ids"]) >= 1 for q in eval_queries)

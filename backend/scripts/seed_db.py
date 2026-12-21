"""Idempotent PostgreSQL + pgvector loader for generated ChurnPulse CSVs.

Run after PostgreSQL is up (e.g. `docker compose up -d db`):
    python backend/scripts/seed_db.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import get_engine, init_schema  # noqa: E402

DEFAULT_DATA_DIR = BACKEND_DIR / "data"


def seed_database(data_dir: Path = DEFAULT_DATA_DIR, apply_schema: bool = True) -> dict[str, int]:
    """Load customers, events, and support tickets into PostgreSQL idempotently."""
    customers_df = pd.read_csv(data_dir / "customers.csv")
    events_df = pd.read_csv(data_dir / "customer_events.csv")
    tickets_df = pd.read_csv(data_dir / "support_tickets.csv")

    if apply_schema:
        init_schema()

    engine = get_engine()
    with engine.begin() as conn:
        # 1. Customers
        conn.execute(
            text(
                """
                INSERT INTO customers (customer_id, plan_tier, tenure_months, monthly_revenue)
                VALUES (:customer_id, :plan_tier, :tenure_months, :monthly_revenue)
                ON CONFLICT (customer_id) DO UPDATE SET
                    plan_tier = EXCLUDED.plan_tier,
                    tenure_months = EXCLUDED.tenure_months,
                    monthly_revenue = EXCLUDED.monthly_revenue
                """
            ),
            customers_df.to_dict(orient="records"),
        )

        # 2. Sequential events (chunked batch inserts)
        event_records = events_df.to_dict(orient="records")
        event_stmt = text(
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
        batch_size = 2000
        for start in range(0, len(event_records), batch_size):
            conn.execute(event_stmt, event_records[start : start + batch_size])

        # 3. Support tickets (embeddings populated in Phase 3 indexer)
        conn.execute(
            text(
                """
                INSERT INTO support_tickets (ticket_id, customer_id, created_at, raw_text, category)
                VALUES (:ticket_id, :customer_id, :created_at, :raw_text, :category)
                ON CONFLICT (ticket_id) DO UPDATE SET
                    customer_id = EXCLUDED.customer_id,
                    created_at = EXCLUDED.created_at,
                    raw_text = EXCLUDED.raw_text,
                    category = EXCLUDED.category
                """
            ),
            tickets_df.to_dict(orient="records"),
        )

    return {
        "customers": len(customers_df),
        "events": len(event_records),
        "tickets": len(tickets_df),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed PostgreSQL with ChurnPulse CSVs.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--skip-schema", action="store_true")
    args = parser.parse_args()

    counts = seed_database(data_dir=args.data_dir, apply_schema=not args.skip_schema)
    print(f"Seeded PostgreSQL successfully: {counts}")


if __name__ == "__main__":
    main()

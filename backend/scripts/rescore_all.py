"""Re-score every customer in PostgreSQL using the latest trained LSTM checkpoint.

Preserves each account's latest generated playbook_json (if any) so re-calibrating
risk tiers never loses previously generated playbooks.

Usage inside Docker:
    docker compose exec backend python scripts/rescore_all.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import get_engine  # noqa: E402
from app.ml.predictor import ChurnPredictor  # noqa: E402


def rescore_all() -> dict[str, int]:
    predictor = ChurnPredictor()
    if not predictor.is_ready:
        raise RuntimeError("LSTM model artifacts are missing. Run scripts/train_lstm.py first.")

    engine = get_engine()
    with engine.connect() as conn:
        cids = list(
            conn.execute(text("SELECT customer_id FROM customers ORDER BY customer_id")).scalars().all()
        )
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
        pb_rows = (
            conn.execute(
                text(
                    """
                    SELECT DISTINCT ON (customer_id) customer_id, playbook_json
                    FROM churn_predictions
                    WHERE playbook_json IS NOT NULL
                    ORDER BY customer_id, predicted_at DESC
                    """
                )
            )
            .mappings()
            .all()
        )

    latest_playbooks = {r["customer_id"]: r["playbook_json"] for r in pb_rows}
    events_df = pd.DataFrame([dict(r) for r in events_rows])
    grouped = {cid: grp for cid, grp in events_df.groupby("customer_id", sort=False)}
    now = datetime.now(timezone.utc)

    records = []
    tier_counts = {"Low": 0, "Medium": 0, "High": 0}
    for cid in cids:
        grp = grouped.get(cid)
        if grp is None or grp.empty:
            continue
        res = predictor.predict_events(grp)
        tier_counts[res["risk_tier"]] += 1
        pb = latest_playbooks.get(cid)
        records.append(
            {
                "cid": cid,
                "ts": now,
                "prob": res["churn_probability"],
                "tier": res["risk_tier"],
                "playbook": json.dumps(pb) if pb is not None else None,
            }
        )

    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO churn_predictions
                    (customer_id, predicted_at, churn_probability, risk_tier, playbook_json)
                VALUES
                    (:cid, :ts, :prob, :tier, CAST(:playbook AS jsonb))
                """
            ),
            records,
        )
    return {"rescored": len(records), **tier_counts}


if __name__ == "__main__":
    print(json.dumps(rescore_all(), indent=2))

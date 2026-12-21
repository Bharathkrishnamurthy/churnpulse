"""Generate realistic synthetic ChurnPulse datasets.

Produces paired:
- customers.csv: account metadata (plan_tier, tenure_months, monthly_revenue)
- customer_events.csv: 60 days of daily sequential behavioral logs per customer
- support_tickets.csv: unstructured tickets & NPS notes with exact error codes,
  billing invoice IDs, and product module names (includes multi-paragraph tickets
  to exercise chunking in Hybrid RAG)
- customer_labels.csv: ground-truth binary churn labels (evaluation/training only)
- eval_queries.json: labeled retrieval benchmark queries (Recall@K)
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = BACKEND_DIR / "data"

PLAN_TIERS = ["Starter", "Growth", "Enterprise"]
PLAN_WEIGHTS = [0.45, 0.35, 0.20]
PLAN_REVENUE_RANGE = {
    "Starter": (49.0, 149.0),
    "Growth": (249.0, 799.0),
    "Enterprise": (1200.0, 4800.0),
}
PLAN_ACTIVITY_SCALE = {
    "Starter": 0.75,
    "Growth": 1.10,
    "Enterprise": 1.65,
}
PLAN_BASE_CHURN = {
    "Starter": 0.36,
    "Growth": 0.25,
    "Enterprise": 0.16,
}

# Templates embed exact error codes, invoice patterns, and module names
# so hybrid retrieval (dense + full-text) has clear measurable advantages.
HIGH_RISK_TEMPLATES: dict[str, list[str]] = {
    "Billing": [
        (
            "Invoice {invoice} failed twice with error {code} on our corporate card "
            "inside BillingVault. Finance is threatening to cancel our {plan} plan "
            "before the next renewal cycle unless we resolve the double-charge immediately."
        ),
        (
            "We noticed an unexpected overage charge of ${amount} on {invoice}. "
            "Automated retry threw {code} and locked our CheckoutSDK seats for four hours. "
            "Please escalate to billing leadership—we are evaluating a competitor this week.\n\n"
            "Follow-up from AP team: Our VP requested a cancellation quote if the credit "
            "memo for {invoice} is not issued within 48 hours. This is the second billing "
            "incident in 60 days and trust in BillingVault is very low."
        ),
    ],
    "Reliability": [
        (
            "WebhookSync jobs keep dropping with timeout {code} during peak traffic hours. "
            "Our operations team lost three hours of order reconciliation today and our "
            "engineering lead asked us to prepare an exit checklist."
        ),
        (
            "AnalyticsExport crashed repeatedly with {code}, returning truncated CSV files "
            "for the past five days. Stakeholders cannot run weekly board reports and are "
            "seriously questioning whether to renew our {plan} subscription.\n\n"
            "Technical details captured from browser console: request failed against "
            "AnalyticsExport batch worker with status {code}. Retrying after clearing "
            "sessions produced the same failure across three separate user accounts."
        ),
    ],
    "Integration": [
        (
            "SSO-SAML login broke right after your latest patch, throwing {code} for every "
            "okta-federated employee. Until SSO-SAML works reliably, half our team cannot "
            "log in at all and leadership has paused adoption."
        ),
        (
            "Our CRM connector hit rate-limit error {code} even though we stayed below "
            "the documented quota on WebhookSync. Sync lag is over 6 hours and sales reps "
            "have reverted to spreadsheets."
        ),
    ],
    "Onboarding": [
        (
            "Three weeks after kickoff we still cannot finish configuring CheckoutSDK "
            "because the migration validator throws {code}. Nobody from onboarding replied "
            "to our last two threads and we are close to writing off this rollout."
        ),
    ],
    "Account & NPS": [
        (
            "NPS 2/10: Value does not match our {plan} bill anymore. Between repeated "
            "{code} errors in AnalyticsExport and slow support turnaround, we are actively "
            "testing an alternative vendor before renewal."
        ),
        (
            "NPS 3/10: Our team stopped logging in daily because CheckoutSDK cart alerts "
            "keep firing false positives and BillingVault invoice {invoice} took a week "
            "to sort out. Please send our contract termination terms."
        ),
    ],
}

HEALTHY_TEMPLATES: dict[str, list[str]] = {
    "Feature Gap": [
        (
            "Loving AnalyticsExport so far—would it be possible to add scheduled Slack "
            "digests on Monday mornings for our {plan} workspace? No blocker, just a "
            "wishlist request from our ops manager."
        ),
        (
            "Can we customize role permissions inside WebhookSync so contractors only see "
            "sandbox events? The core workflow works smoothly for us."
        ),
    ],
    "Onboarding": [
        (
            "Quick how-to question: where do we rotate the public key in CheckoutSDK "
            "without invalidating active sessions? Thanks for the fast docs link earlier!"
        ),
        (
            "Adding four new team seats next week and want to enable SSO-SAML group "
            "mapping. Could you share the recommended config checklist?"
        ),
    ],
    "Billing": [
        (
            "Please email a PDF copy of receipt {invoice} to accounting for our annual "
            "audit. Everything charged correctly on BillingVault."
        ),
        (
            "We are growing usage fast and considering upgrading from {plan}. Can an "
            "account manager share volume discount tiers before next quarter?"
        ),
    ],
    "Account & NPS": [
        (
            "NPS 9/10: AnalyticsExport saved our finance team five hours this week and "
            "WebhookSync has been rock solid all quarter."
        ),
        (
            "NPS 8/10: Smooth experience overall. Occasional minor delay loading large "
            "CheckoutSDK reports, but support responded within an hour and helped fix it."
        ),
    ],
    "Reliability": [
        (
            "Saw a brief {code} warning during yesterday's maintenance window on "
            "WebhookSync; it recovered on retry after two minutes. Just logging it FYI."
        ),
    ],
}

ERROR_CODES = {
    "Billing": ["PAY-402-DECLINED", "INV-LOCK-409", "BILL-TIMEOUT-504"],
    "Reliability": ["ERR-5042", "SYNC-TIMEOUT-900", "EXPORT-503-OOM"],
    "Integration": ["ERR-SSO-403", "API-429-RATE", "HOOK-TLS-495"],
    "Onboarding": ["MIG-VAL-422", "KEY-ROT-401"],
    "Account & NPS": ["ERR-5042", "PAY-402-DECLINED", "EXPORT-503-OOM"],
    "Feature Gap": ["N/A"],
}


def generate_dataset(
    n_customers: int = 300,
    n_days: int = 60,
    seed: int = 42,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, int]:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    end_date = date(2026, 12, 20)
    start_date = end_date - timedelta(days=n_days - 1)

    customers_rows: list[dict[str, object]] = []
    labels_rows: list[dict[str, object]] = []
    events_rows: list[dict[str, object]] = []
    tickets_rows: list[dict[str, object]] = []

    ticket_counter = 1
    eval_code_examples: dict[str, list[str]] = {}
    eval_invoice_examples: list[tuple[str, str, str]] = []  # (customer_id, invoice, ticket_id)

    for i in range(1, n_customers + 1):
        customer_id = f"CUST-{i:04d}"
        plan = str(rng.choice(PLAN_TIERS, p=PLAN_WEIGHTS))
        rev_lo, rev_hi = PLAN_REVENUE_RANGE[plan]
        monthly_revenue = round(float(rng.uniform(rev_lo, rev_hi)), 2)

        tenure_months = int(
            np.clip(
                rng.normal(loc=18 if plan == "Enterprise" else 11, scale=8),
                1,
                48,
            )
        )

        # Slightly higher churn for lower tenure & lower tier, with realistic randomness
        tenure_adj = 0.08 if tenure_months < 6 else (-0.06 if tenure_months > 20 else 0.0)
        churn_prob_true = float(np.clip(PLAN_BASE_CHURN[plan] + tenure_adj, 0.08, 0.55))
        churned = int(rng.random() < churn_prob_true)

        customers_rows.append(
            {
                "customer_id": customer_id,
                "plan_tier": plan,
                "tenure_months": tenure_months,
                "monthly_revenue": monthly_revenue,
            }
        )
        labels_rows.append({"customer_id": customer_id, "churned": churned})

        scale = PLAN_ACTIVITY_SCALE[plan]
        base_logins = float(rng.uniform(5.0, 11.0) * scale)
        base_session = float(rng.uniform(14.0, 32.0))
        base_orders = float(rng.uniform(1.0, 3.2) * scale)
        base_drops = float(rng.uniform(0.3, 1.3))

        # Decay profile parameters for churners (and occasional noisy dip for retained)
        decay_start = int(rng.integers(24, 46)) if churned else int(rng.integers(32, 52))
        decay_strength = float(rng.uniform(0.35, 0.85)) if churned else float(rng.uniform(0.0, 0.22))
        is_sudden_drop = bool(rng.random() < 0.35) if churned else False

        ticket_days: list[int] = []
        for d in range(n_days):
            event_date = start_date + timedelta(days=d)
            is_weekend = event_date.weekday() >= 5
            weekend_factor = 0.65 if is_weekend else 1.0

            if d < decay_start:
                health = 1.0
            else:
                progress = (d - decay_start) / max(1, n_days - 1 - decay_start)
                if is_sudden_drop:
                    health = max(0.08, 1.0 - decay_strength * (0.65 + 0.35 * progress))
                else:
                    health = max(0.08, 1.0 - decay_strength * progress)

            # Mild upward noise on retained accounts or gentle fluctuation
            fluct = float(rng.normal(1.0, 0.14))
            eff_health = max(0.05, health * fluct)

            logins = max(0, int(rng.poisson(max(0.2, base_logins * weekend_factor * eff_health))))
            session_duration = round(
                max(
                    0.0,
                    float(rng.normal(base_session * eff_health, 4.5))
                    if logins > 0
                    else 0.0,
                ),
                2,
            )
            orders = max(0, int(rng.poisson(max(0.05, base_orders * weekend_factor * eff_health))))

            # Cart drops and tickets spike as health deteriorates
            stress = max(0.0, 1.0 - health)
            drop_rate = base_drops + stress * (3.8 if churned else 1.2)
            cart_drops = max(0, int(rng.poisson(drop_rate)))

            ticket_rate = (0.025 + stress * 0.20) if churned else 0.028
            tickets_opened = int(rng.binomial(2, min(0.55, ticket_rate)))

            events_rows.append(
                {
                    "customer_id": customer_id,
                    "event_date": event_date.isoformat(),
                    "logins": logins,
                    "session_duration": session_duration,
                    "orders": orders,
                    "cart_drops": cart_drops,
                    "tickets_opened": tickets_opened,
                }
            )

            for _ in range(tickets_opened):
                ticket_days.append(d)

        # Ensure churners have at least 2 tickets and retained at least 1 so RAG works on every customer
        min_tickets = 2 if churned else 1
        while len(ticket_days) < min_tickets:
            day_idx = int(rng.integers(max(0, n_days - 28), n_days))
            ticket_days.append(day_idx)

        for day_idx in sorted(ticket_days):
            ticket_id = f"TKT-{ticket_counter:05d}"
            ticket_counter += 1

            # Most churner tickets in the decay window are negative; some healthy noise remains
            in_late_window = day_idx >= decay_start
            use_high_risk = (
                bool(rng.random() < (0.86 if in_late_window else 0.45))
                if churned
                else bool(rng.random() < 0.14)
            )
            pool = HIGH_RISK_TEMPLATES if use_high_risk else HEALTHY_TEMPLATES
            category = str(rng.choice(list(pool.keys())))
            template = str(rng.choice(pool[category]))
            code = str(rng.choice(ERROR_CODES[category]))
            invoice = f"INV-2026-{int(rng.integers(1000, 9999))}"
            amount = int(rng.integers(180, 1450))

            raw_text = template.format(
                code=code,
                invoice=invoice,
                amount=amount,
                plan=plan,
            )

            t_date = start_date + timedelta(days=day_idx)
            created_at = datetime(
                t_date.year,
                t_date.month,
                t_date.day,
                int(rng.integers(8, 20)),
                int(rng.integers(0, 59)),
                0,
                tzinfo=timezone.utc,
            ).isoformat()

            tickets_rows.append(
                {
                    "ticket_id": ticket_id,
                    "customer_id": customer_id,
                    "created_at": created_at,
                    "raw_text": raw_text,
                    "category": category,
                }
            )

            # Collect labeled queries for Retrieval Recall@K evaluation
            if code != "N/A" and code in raw_text:
                eval_code_examples.setdefault(code, []).append(ticket_id)
            if invoice in raw_text and len(eval_invoice_examples) < 15:
                eval_invoice_examples.append((customer_id, invoice, ticket_id))

    pd.DataFrame(customers_rows).to_csv(out_dir / "customers.csv", index=False)
    pd.DataFrame(labels_rows).to_csv(out_dir / "customer_labels.csv", index=False)
    pd.DataFrame(events_rows).to_csv(out_dir / "customer_events.csv", index=False)
    pd.DataFrame(tickets_rows).to_csv(out_dir / "support_tickets.csv", index=False)

    # Build a small labeled evaluation set for Phase 3 Hybrid RAG Recall@K
    eval_queries: list[dict[str, object]] = []
    for code, tids in sorted(eval_code_examples.items())[:8]:
        eval_queries.append(
            {
                "query": f"customer encountering error {code}",
                "query_type": "exact_code",
                "customer_id": None,
                "relevant_ticket_ids": tids,
            }
        )
    for cust_id, inv, tid in eval_invoice_examples[:5]:
        eval_queries.append(
            {
                "query": f"billing issue with invoice {inv}",
                "query_type": "exact_invoice",
                "customer_id": cust_id,
                "relevant_ticket_ids": [tid],
            }
        )
    semantic_targets = [
        ("evaluating a competitor before renewal", "Billing", "competitor"),
        ("truncated CSV files blocking board reports", "Reliability", "truncated CSV"),
        ("okta federated login broken after patch", "Integration", "okta-federated"),
        ("contract termination terms due to cart alerts", "Account & NPS", "termination"),
    ]
    for q_text, cat, needle in semantic_targets:
        matches = [
            str(r["ticket_id"])
            for r in tickets_rows
            if r["category"] == cat and needle.lower() in str(r["raw_text"]).lower()
        ]
        if matches:
            eval_queries.append(
                {
                    "query": q_text,
                    "query_type": "semantic",
                    "customer_id": None,
                    "relevant_ticket_ids": matches,
                }
            )

    (out_dir / "eval_queries.json").write_text(
        json.dumps(eval_queries, indent=2),
        encoding="utf-8",
    )

    return {
        "customers": len(customers_rows),
        "events": len(events_rows),
        "tickets": len(tickets_rows),
        "churned": sum(int(r["churned"]) for r in labels_rows),
        "eval_queries": len(eval_queries),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic ChurnPulse data.")
    parser.add_argument("--customers", type=int, default=300)
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    stats = generate_dataset(
        n_customers=args.customers,
        n_days=args.days,
        seed=args.seed,
        out_dir=args.out_dir,
    )
    print(f"Generated ChurnPulse dataset in {args.out_dir}: {json.dumps(stats)}")


if __name__ == "__main__":
    main()

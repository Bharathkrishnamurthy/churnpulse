"""Phase 3 tests: chunking, RRF fusion, exact-code FTS query, and grounded playbooks."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.rag.chunking import chunk_text, chunk_ticket  # noqa: E402
from app.rag.playbook import (  # noqa: E402
    generate_deterministic_playbook,
    generate_retention_playbook,
    verify_playbook_grounding,
)
from app.rag.retriever import (  # noqa: E402
    RetrievedChunk,
    build_fts_query_text,
    extract_exact_identifiers,
    rrf_fuse,
)
from scripts.eval_rag import compute_recall_at_k  # noqa: E402


def test_chunking_preserves_short_and_splits_long() -> None:
    short = "Invoice INV-2026-4411 failed with PAY-402-DECLINED."
    assert chunk_text(short, max_chars=200) == [short]

    multi_para = ("Paragraph one about WebhookSync timeout ERR-5042. " * 6) + "\n\n" + (
        "Paragraph two detailing exit timeline and board escalation. " * 6
    )
    chunks = chunk_ticket("TKT-00010", "CUST-0005", multi_para, "Reliability", max_chars=350)
    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.ticket_id == "TKT-00010" and c.category == "Reliability" for c in chunks)


def test_exact_identifier_extraction_and_fts_query() -> None:
    q = "Why is customer hitting ERR-5042 on invoice INV-2026-8841?"
    codes = extract_exact_identifiers(q)
    assert "ERR-5042" in codes
    assert "INV-2026-8841" in codes

    fts = build_fts_query_text(q)
    assert '"ERR-5042"' in fts
    assert '"INV-2026-8841"' in fts
    assert " OR " in fts


def test_rrf_fusion_boosts_items_in_both_legs() -> None:
    dense = [
        {"chunk_id": 1, "ticket_id": "T1", "customer_id": "C1", "chunk_index": 0, "chunk_text": "a", "category": "Billing", "score": 0.91},
        {"chunk_id": 2, "ticket_id": "T2", "customer_id": "C1", "chunk_index": 0, "chunk_text": "b", "category": "Reliability", "score": 0.85},
    ]
    fts = [
        {"chunk_id": 2, "ticket_id": "T2", "customer_id": "C1", "chunk_index": 0, "chunk_text": "b", "category": "Reliability", "score": 0.77},
        {"chunk_id": 3, "ticket_id": "T3", "customer_id": "C1", "chunk_index": 0, "chunk_text": "c", "category": "Integration", "score": 0.40},
    ]
    fused = rrf_fuse(dense, fts, rrf_k=60, top_k=3)
    assert [c.ticket_id for c in fused] == ["T2", "T1", "T3"]
    assert fused[0].dense_rank == 2
    assert fused[0].fts_rank == 1
    assert fused[0].rrf_score > fused[1].rrf_score


def test_deterministic_playbook_is_100_percent_grounded() -> None:
    chunks = [
        RetrievedChunk(
            chunk_id=10,
            ticket_id="TKT-00101",
            customer_id="CUST-0009",
            chunk_index=0,
            chunk_text="Invoice INV-2026-5521 failed twice with PAY-402-DECLINED inside BillingVault.",
            category="Billing",
            dense_rank=1,
            fts_rank=1,
            rrf_score=0.032787,
        ),
        RetrievedChunk(
            chunk_id=11,
            ticket_id="TKT-00105",
            customer_id="CUST-0009",
            chunk_index=0,
            chunk_text="WebhookSync jobs keep dropping with timeout ERR-5042 during peak hours.",
            category="Reliability",
            dense_rank=2,
            fts_rank=2,
            rrf_score=0.032258,
        ),
    ]
    drivers = {
        "logins": {"prior_avg": 8.0, "recent_7d_avg": 3.2, "pct_change": -60.0},
        "cart_drops": {"prior_avg": 0.8, "recent_7d_avg": 3.0, "pct_change": 275.0},
    }
    playbook = generate_deterministic_playbook(
        customer_id="CUST-0009",
        plan_tier="Growth",
        monthly_revenue=499.0,
        churn_probability=0.84,
        risk_tier="High",
        behavior_drivers=drivers,
        retrieved_chunks=chunks,
    )
    assert playbook.generator_mode == "deterministic_fallback"
    assert len(playbook.actions) == 2
    assert "PAY-402-DECLINED" in playbook.actions[0].action_title
    assert "ERR-5042" in playbook.actions[1].action_title

    check = verify_playbook_grounding(playbook, chunks)
    assert check["grounding_rate"] == 1.0
    assert check["invalid_citations"] == []

    # Without API key, public entrypoint routes cleanly to deterministic fallback
    pb2 = generate_retention_playbook(
        customer_id="CUST-0009",
        plan_tier="Growth",
        monthly_revenue=499.0,
        churn_probability=0.84,
        risk_tier="High",
        behavior_drivers=drivers,
        retrieved_chunks=chunks,
        api_key="",
    )
    assert pb2.generator_mode == "deterministic_fallback"


def test_recall_at_k_metric() -> None:
    assert compute_recall_at_k(["T1", "T2", "T3"], ["T2", "T4"], k=1) == 0.0
    assert compute_recall_at_k(["T1", "T2", "T3"], ["T2", "T4"], k=2) == 0.5
    assert compute_recall_at_k(["T2", "T2", "T4"], ["T2", "T4"], k=2) == 0.5
    assert compute_recall_at_k(["T2", "T4", "T1"], ["T2", "T4"], k=3) == 1.0

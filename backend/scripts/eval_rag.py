"""Evaluate Hybrid RAG Recall@K (Dense vs FTS vs Hybrid RRF).

Run after `index_tickets.py`:
    python backend/scripts/eval_rag.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.rag.chunking import SentenceTransformerEmbedder  # noqa: E402
from app.rag.retriever import HybridRetriever  # noqa: E402


def compute_recall_at_k(retrieved_ticket_ids: list[str], relevant_ticket_ids: list[str], k: int) -> float:
    rel = set(relevant_ticket_ids)
    if not rel:
        return 0.0
    hits = len(set(retrieved_ticket_ids[:k]) & rel)
    return hits / min(len(rel), k)


def run_eval(eval_path: Path = BACKEND_DIR / "data" / "eval_queries.json", ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, dict[str, float]]:
    from app.database import get_session_factory

    settings = get_settings()
    queries = json.loads(eval_path.read_text(encoding="utf-8"))
    embedder = SentenceTransformerEmbedder(model_name=settings.embedding_model)
    retriever = HybridRetriever(embedder=embedder, rrf_k=settings.rrf_k)
    SessionLocal = get_session_factory()

    results: dict[str, dict[str, float]] = {}
    with SessionLocal() as db:
        for mode in ("dense", "fts", "hybrid"):
            mode_scores: dict[str, list[float]] = {f"recall@{k}": [] for k in ks}
            for q in queries:
                chunks = retriever.retrieve(
                    db=db,
                    query=q["query"],
                    customer_id=q.get("customer_id"),
                    top_k=max(ks) * 2,
                    mode=mode,
                )
                tids = [c.ticket_id for c in chunks]
                for k in ks:
                    mode_scores[f"recall@{k}"].append(
                        compute_recall_at_k(tids, q["relevant_ticket_ids"], k)
                    )
            results[mode] = {
                metric: round(sum(vals) / max(len(vals), 1), 4)
                for metric, vals in mode_scores.items()
            }
    return results


if __name__ == "__main__":
    print(json.dumps(run_eval(), indent=2))

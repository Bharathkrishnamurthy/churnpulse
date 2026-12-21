"""Chunk, embed (all-MiniLM-L6-v2), and index support tickets into pgvector.

Run after PostgreSQL is seeded:
    python backend/scripts/index_tickets.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.database import get_engine  # noqa: E402
from app.rag.chunking import SentenceTransformerEmbedder, chunk_ticket  # noqa: E402
from app.rag.retriever import _format_pgvector  # noqa: E402


def index_all_tickets(batch_size: int = 128) -> dict[str, int]:
    settings = get_settings()
    embedder = SentenceTransformerEmbedder(model_name=settings.embedding_model)
    engine = get_engine()

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT ticket_id, customer_id, raw_text, category FROM support_tickets")
        ).mappings().all()

    all_chunks = []
    for row in rows:
        all_chunks.extend(
            chunk_ticket(
                ticket_id=row["ticket_id"],
                customer_id=row["customer_id"],
                raw_text=row["raw_text"],
                category=row["category"],
            )
        )

    # Embed raw tickets for support_tickets.embedding
    ticket_texts = [f"{r['category']}: {r['raw_text']}" for r in rows]
    ticket_vecs = embedder.embed_texts(ticket_texts)

    # Embed chunked passages for ticket_chunks.embedding
    chunk_texts = [f"{c.category}: {c.chunk_text}" for c in all_chunks]
    chunk_vecs = embedder.embed_texts(chunk_texts)

    with engine.begin() as conn:
        # Update ticket-level vectors
        update_ticket = text(
            "UPDATE support_tickets SET embedding = CAST(:vec AS vector) WHERE ticket_id = :tid"
        )
        for i in range(0, len(rows), batch_size):
            payload = [
                {"tid": r["ticket_id"], "vec": _format_pgvector(v)}
                for r, v in zip(rows[i : i + batch_size], ticket_vecs[i : i + batch_size])
            ]
            conn.execute(update_ticket, payload)

        # Upsert chunks
        upsert_chunk = text(
            """
            INSERT INTO ticket_chunks (ticket_id, customer_id, chunk_index, chunk_text, category, embedding)
            VALUES (:ticket_id, :customer_id, :chunk_index, :chunk_text, :category, CAST(:vec AS vector))
            ON CONFLICT (ticket_id, chunk_index) DO UPDATE SET
                chunk_text = EXCLUDED.chunk_text,
                category = EXCLUDED.category,
                embedding = EXCLUDED.embedding
            """
        )
        for i in range(0, len(all_chunks), batch_size):
            payload = [
                {
                    "ticket_id": c.ticket_id,
                    "customer_id": c.customer_id,
                    "chunk_index": c.chunk_index,
                    "chunk_text": c.chunk_text,
                    "category": c.category,
                    "vec": _format_pgvector(v),
                }
                for c, v in zip(all_chunks[i : i + batch_size], chunk_vecs[i : i + batch_size])
            ]
            conn.execute(upsert_chunk, payload)

    return {"tickets_indexed": len(rows), "chunks_indexed": len(all_chunks)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed and index support tickets into pgvector.")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    stats = index_all_tickets(batch_size=args.batch_size)
    print(f"Indexed tickets into pgvector: {stats}")


if __name__ == "__main__":
    main()

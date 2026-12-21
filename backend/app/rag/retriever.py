"""Hybrid RAG retriever combining PostgreSQL pgvector cosine search and FTS via RRF."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from app.rag.chunking import Embedder

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

CODE_OR_ID_PATTERN = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z0-9]{2,})+\b")


@dataclass
class RetrievedChunk:
    chunk_id: int
    ticket_id: str
    customer_id: str
    chunk_index: int
    chunk_text: str
    category: str
    dense_rank: int | None = None
    fts_rank: int | None = None
    dense_score: float | None = None
    fts_score: float | None = None
    rrf_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_exact_identifiers(query: str) -> list[str]:
    """Pull hyphenated error codes / invoice IDs like ERR-5042 or INV-2026-1234."""
    return CODE_OR_ID_PATTERN.findall(query or "")


def build_fts_query_text(query: str) -> str:
    """Build a PostgreSQL websearch_to_tsquery string favoring exact codes if present."""
    cleaned = (query or "").strip()
    if not cleaned:
        return ""
    codes = extract_exact_identifiers(cleaned)
    if codes:
        # Quote exact identifiers so PostgreSQL phrase-matches hyphenated codes
        quoted = [f'"{code}"' for code in codes]
        remaining = CODE_OR_ID_PATTERN.sub(" ", cleaned).strip()
        if remaining:
            # Join with OR so matching either exact code or remaining topic terms scores
            return " OR ".join(quoted + [remaining])
        return " OR ".join(quoted)
    return cleaned


def rrf_fuse(
    dense_results: list[dict[str, Any]],
    fts_results: list[dict[str, Any]],
    rrf_k: int = 60,
    top_k: int = 5,
) -> list[RetrievedChunk]:
    """Fuse ranked dense vector and full-text lists using Reciprocal Rank Fusion.

    RRF(d) = sum_{leg} 1 / (rrf_k + rank_leg(d)), where rank starts at 1.
    """
    merged: dict[int, RetrievedChunk] = {}

    for rank, row in enumerate(dense_results, start=1):
        cid = int(row["chunk_id"])
        item = merged.get(cid)
        if item is None:
            item = RetrievedChunk(
                chunk_id=cid,
                ticket_id=str(row["ticket_id"]),
                customer_id=str(row["customer_id"]),
                chunk_index=int(row["chunk_index"]),
                chunk_text=str(row["chunk_text"]),
                category=str(row["category"]),
            )
            merged[cid] = item
        item.dense_rank = rank
        item.dense_score = round(float(row["score"]), 4)
        item.rrf_score += 1.0 / (rrf_k + rank)

    for rank, row in enumerate(fts_results, start=1):
        cid = int(row["chunk_id"])
        item = merged.get(cid)
        if item is None:
            item = RetrievedChunk(
                chunk_id=cid,
                ticket_id=str(row["ticket_id"]),
                customer_id=str(row["customer_id"]),
                chunk_index=int(row["chunk_index"]),
                chunk_text=str(row["chunk_text"]),
                category=str(row["category"]),
            )
            merged[cid] = item
        item.fts_rank = rank
        item.fts_score = round(float(row["score"]), 4)
        item.rrf_score += 1.0 / (rrf_k + rank)

    ranked = sorted(
        merged.values(),
        key=lambda x: (
            -x.rrf_score,
            -(x.dense_score or 0.0),
            -(x.fts_score or 0.0),
            x.chunk_id,
        ),
    )
    for item in ranked:
        item.rrf_score = round(item.rrf_score, 6)
    return ranked[:top_k]


def _format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{float(v):.6f}" for v in vec) + "]"


class HybridRetriever:
    """Executes dense pgvector cosine + PostgreSQL FTS queries fused via RRF."""

    def __init__(self, embedder: Embedder, rrf_k: int = 60) -> None:
        self.embedder = embedder
        self.rrf_k = rrf_k

    def dense_search(
        self,
        db: Session,
        query_embedding: list[float],
        customer_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        from sqlalchemy import text

        vec_literal = _format_pgvector(query_embedding)
        where_clause = "WHERE customer_id = :customer_id" if customer_id else ""
        sql = text(
            f"""
            SELECT
                id AS chunk_id,
                ticket_id,
                customer_id,
                chunk_index,
                chunk_text,
                category,
                1 - (embedding <=> CAST(:qvec AS vector)) AS score
            FROM ticket_chunks
            {where_clause}
            ORDER BY embedding <=> CAST(:qvec AS vector)
            LIMIT :limit
            """
        )
        params: dict[str, Any] = {"qvec": vec_literal, "limit": limit}
        if customer_id:
            params["customer_id"] = customer_id
        rows = db.execute(sql, params).mappings().all()
        return [dict(r) for r in rows]

    def fts_search(
        self,
        db: Session,
        query: str,
        customer_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        from sqlalchemy import text

        fts_query = build_fts_query_text(query)
        if not fts_query:
            return []
        cust_filter = "AND customer_id = :customer_id" if customer_id else ""
        sql = text(
            f"""
            WITH q AS (
                SELECT websearch_to_tsquery('english', :fts_query) AS tsq
            )
            SELECT
                tc.id AS chunk_id,
                tc.ticket_id,
                tc.customer_id,
                tc.chunk_index,
                tc.chunk_text,
                tc.category,
                ts_rank_cd(tc.search_tsv, q.tsq) AS score
            FROM ticket_chunks tc, q
            WHERE tc.search_tsv @@ q.tsq
            {cust_filter}
            ORDER BY score DESC
            LIMIT :limit
            """
        )
        params: dict[str, Any] = {"fts_query": fts_query, "limit": limit}
        if customer_id:
            params["customer_id"] = customer_id
        rows = db.execute(sql, params).mappings().all()
        return [dict(r) for r in rows]

    def retrieve(
        self,
        db: Session,
        query: str,
        customer_id: str | None = None,
        top_k: int = 5,
        candidate_limit: int = 20,
        mode: str = "hybrid",
    ) -> list[RetrievedChunk]:
        """Run 'hybrid' (RRF), 'dense', or 'fts' retrieval over ticket_chunks."""
        if mode == "dense":
            qvec = self.embedder.embed_query(query)
            dense = self.dense_search(db, qvec, customer_id=customer_id, limit=candidate_limit)
            return rrf_fuse(dense, [], rrf_k=self.rrf_k, top_k=top_k)

        if mode == "fts":
            fts = self.fts_search(db, query, customer_id=customer_id, limit=candidate_limit)
            return rrf_fuse([], fts, rrf_k=self.rrf_k, top_k=top_k)

        qvec = self.embedder.embed_query(query)
        dense = self.dense_search(db, qvec, customer_id=customer_id, limit=candidate_limit)
        fts = self.fts_search(db, query, customer_id=customer_id, limit=candidate_limit)
        return rrf_fuse(dense, fts, rrf_k=self.rrf_k, top_k=top_k)

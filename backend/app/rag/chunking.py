"""Ticket text chunking and lazy Sentence-Transformers embedding helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class TicketChunk:
    ticket_id: str
    customer_id: str
    chunk_index: int
    chunk_text: str
    category: str


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


def chunk_text(
    text: str,
    max_chars: int = 420,
    overlap_chars: int = 60,
) -> list[str]:
    """Split ticket text on paragraph boundaries first, then sliding windows.

    Short tickets remain a single chunk so citations stay crisp and intact.
    """
    cleaned = re.sub(r"\r\n?", "\n", (text or "").strip())
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n{2,}", cleaned) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            # Split oversized paragraph on word boundaries with overlap
            start = 0
            while start < len(para):
                end = min(len(para), start + max_chars)
                if end < len(para):
                    space_idx = para.rfind(" ", start, end)
                    if space_idx > start + max_chars // 2:
                        end = space_idx
                piece = para[start:end].strip()
                if piece:
                    chunks.append(piece)
                if end >= len(para):
                    break
                start = max(start + 1, end - overlap_chars)
        elif not current:
            current = para
        elif len(current) + 2 + len(para) <= max_chars:
            current = f"{current}\n\n{para}"
        else:
            chunks.append(current)
            current = para

    if current:
        chunks.append(current)

    return chunks


def chunk_ticket(
    ticket_id: str,
    customer_id: str,
    raw_text: str,
    category: str,
    max_chars: int = 420,
    overlap_chars: int = 60,
) -> list[TicketChunk]:
    """Chunk one support ticket row into indexed TicketChunk records."""
    pieces = chunk_text(raw_text, max_chars=max_chars, overlap_chars=overlap_chars)
    return [
        TicketChunk(
            ticket_id=ticket_id,
            customer_id=customer_id,
            chunk_index=idx,
            chunk_text=piece,
            category=category,
        )
        for idx, piece in enumerate(pieces)
    ]


class SentenceTransformerEmbedder:
    """Lazy wrapper around `sentence-transformers` all-MiniLM-L6-v2 (384-dim)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        arr = np.asarray(vecs, dtype=np.float32)
        return arr.tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]

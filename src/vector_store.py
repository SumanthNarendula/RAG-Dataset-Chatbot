"""FAISS vector store using normalized embeddings and cosine similarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import faiss
import numpy as np

from src.data_loader import FAQRecord
from src.embeddings import l2_normalize


class VectorStoreError(RuntimeError):
    """Raised when building or querying the FAISS index fails."""


@dataclass(frozen=True)
class SearchResult:
    """Single FAISS similarity search result paired with its source record."""

    record: FAQRecord
    score: float
    rank: int


class FAISSVectorStore:
    """In-memory FAISS IndexFlatIP store for cosine similarity search."""

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._records: list[FAQRecord] = []
        self._dimension: int | None = None

    @property
    def ntotal(self) -> int:
        """Return the number of indexed vectors."""
        return int(self._index.ntotal) if self._index is not None else 0

    @property
    def is_empty(self) -> bool:
        """Return True if no records are currently indexed."""
        return self.ntotal == 0 or len(self._records) == 0

    @property
    def dimension(self) -> int | None:
        """Return the embedding dimension of the current index."""
        return self._dimension

    def clear(self) -> None:
        """Reset the FAISS index and remove all stored records."""
        self._index = None
        self._records = []
        self._dimension = None

    def build_index(self, embeddings: np.ndarray, records: Sequence[FAQRecord]) -> int:
        """Build or rebuild the FAISS index from normalized embeddings and source records.

        Args:
            embeddings: 2D numpy array of shape (N, D).
            records: Sequence of N FAQRecord objects aligned with embeddings.

        Returns:
            Number of indexed records.
        """
        record_list = list(records)
        if len(record_list) == 0:
            self.clear()
            return 0

        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim != 2:
            raise VectorStoreError(
                f"Expected a 2D embedding matrix, received array with shape {arr.shape}."
            )
        if arr.shape[0] != len(record_list):
            raise VectorStoreError(
                f"Mismatch between embedding count ({arr.shape[0]}) "
                f"and record count ({len(record_list)})."
            )

        normalized = np.ascontiguousarray(l2_normalize(arr), dtype=np.float32)
        dim = int(normalized.shape[1])

        index = faiss.IndexFlatIP(dim)
        index.add(normalized)

        self._index = index
        self._records = record_list
        self._dimension = dim
        return self.ntotal

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        """Search the FAISS index for the top-k most similar records by cosine similarity."""
        if self.is_empty or self._index is None or top_k <= 0:
            return []

        query_vec = np.ascontiguousarray(l2_normalize(query_embedding), dtype=np.float32)
        if self._dimension is not None and query_vec.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding dimension ({query_vec.shape[1]}) does not match "
                f"index dimension ({self._dimension})."
            )

        k = min(int(top_k), self.ntotal)
        scores, indices = self._index.search(query_vec, k)

        results: list[SearchResult] = []
        rank_counter = 1
        for raw_score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._records):
                continue
            clamped_score = float(max(-1.0, min(1.0, raw_score)))
            results.append(
                SearchResult(
                    record=self._records[int(idx)],
                    score=clamped_score,
                    rank=rank_counter,
                )
            )
            rank_counter += 1

        results.sort(key=lambda item: item.score, reverse=True)
        return results

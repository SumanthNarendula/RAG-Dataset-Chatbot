"""Sentence Transformer embedding generation with L2 normalization."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


class EmbeddingError(RuntimeError):
    """Raised when loading the embedding model or encoding text fails."""


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Safely L2-normalize 2D embedding vectors as float32 for cosine similarity."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(np.float32)


class EmbeddingService:
    """Generates normalized embeddings using Sentence Transformers (all-MiniLM-L6-v2)."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load and cache the SentenceTransformer model instance."""
        if self._model is None:
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load SentenceTransformer model '{self.model_name}': {exc}"
                ) from exc
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Return the vector dimension produced by the configured model."""
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            raise EmbeddingError("Unable to determine embedding dimension from model.")
        return int(dim)

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Generate normalized float32 embeddings for a sequence of document strings."""
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned:
            return np.empty((0, self.embedding_dimension), dtype=np.float32)

        try:
            vectors = self.model.encode(
                cleaned,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return l2_normalize(vectors)
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate document embeddings: {exc}") from exc

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized float32 embedding vector for a single user query."""
        cleaned = str(query).strip()
        if not cleaned:
            raise EmbeddingError("Cannot generate embedding for an empty query.")

        try:
            vector = self.model.encode(
                [cleaned],
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return l2_normalize(vector)
        except Exception as exc:
            raise EmbeddingError(f"Failed to generate query embedding: {exc}") from exc

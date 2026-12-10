"""Semantic retrieval pipeline with configurable relevance thresholding."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from src.embeddings import EmbeddingService
from src.vector_store import FAISSVectorStore, SearchResult

DEFAULT_TOP_K = 3
DEFAULT_RELEVANCE_THRESHOLD = 0.45


@dataclass
class RetrievalResult:
    """Result of semantic search and relevance threshold evaluation."""

    query: str
    is_sufficient: bool
    top_score: float
    threshold: float
    retrieved_records: list[SearchResult] = field(default_factory=list)
    relevant_records: list[SearchResult] = field(default_factory=list)
    context_text: str = ""
    reason: str = ""


def format_context_for_llm(results: list[SearchResult]) -> str:
    """Format retrieved records into structured reference context for the LLM."""
    if not results:
        return ""

    blocks: list[str] = []
    for item in results:
        rec = item.record
        blocks.append(
            f"[Record {rec.record_id} | Row {rec.source_row} | "
            f"Category: {rec.category} | Similarity: {item.score:.4f}]\n"
            f"Question: {rec.question}\n"
            f"Answer: {rec.answer}"
        )
    return "\n\n---\n\n".join(blocks)


class Retriever:
    """Coordinates query embedding, FAISS top-k search, and threshold filtering."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: FAISSVectorStore,
        top_k: int | None = None,
        relevance_threshold: float | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.top_k = top_k if top_k is not None else int(os.getenv("TOP_K", DEFAULT_TOP_K))
        self.relevance_threshold = (
            float(relevance_threshold)
            if relevance_threshold is not None
            else float(os.getenv("RELEVANCE_THRESHOLD", DEFAULT_RELEVANCE_THRESHOLD))
        )

    def retrieve(
        self,
        question: str,
        relevance_threshold: float | None = None,
        top_k: int | None = None,
    ) -> RetrievalResult:
        """Retrieve top-k records and verify whether context meets the relevance threshold."""
        cleaned_question = str(question).strip()
        threshold = (
            float(relevance_threshold)
            if relevance_threshold is not None
            else self.relevance_threshold
        )
        effective_k = int(top_k) if top_k is not None else self.top_k

        if not cleaned_question:
            return RetrievalResult(
                query="",
                is_sufficient=False,
                top_score=0.0,
                threshold=threshold,
                reason="Empty question provided.",
            )

        if self.vector_store.is_empty:
            return RetrievalResult(
                query=cleaned_question,
                is_sufficient=False,
                top_score=0.0,
                threshold=threshold,
                reason="Vector index is empty.",
            )

        query_vec = self.embedding_service.embed_query(cleaned_question)
        search_results = self.vector_store.search(query_vec, top_k=effective_k)

        if not search_results:
            return RetrievalResult(
                query=cleaned_question,
                is_sufficient=False,
                top_score=0.0,
                threshold=threshold,
                reason="No matching records found in the FAISS index.",
            )

        top_score = search_results[0].score
        is_sufficient = top_score >= threshold

        if not is_sufficient:
            return RetrievalResult(
                query=cleaned_question,
                is_sufficient=False,
                top_score=top_score,
                threshold=threshold,
                retrieved_records=search_results,
                relevant_records=[],
                context_text="",
                reason=(
                    f"Top similarity score ({top_score:.4f}) is below the "
                    f"relevance threshold ({threshold:.2f})."
                ),
            )

        # Keep supporting records from top-k that stay near the relevance floor
        # so multi-record questions retain secondary relevant records while excluding noise.
        support_floor = max(0.25, threshold - 0.12)
        relevant_records = [res for res in search_results if res.score >= support_floor]
        if not relevant_records:
            relevant_records = [search_results[0]]

        context_text = format_context_for_llm(relevant_records)
        return RetrievalResult(
            query=cleaned_question,
            is_sufficient=True,
            top_score=top_score,
            threshold=threshold,
            retrieved_records=search_results,
            relevant_records=relevant_records,
            context_text=context_text,
            reason="Relevant context retrieved above threshold.",
        )

"""Live Groq API integration tests (skipped automatically when GROQ_API_KEY is unset)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from src.chatbot import DatasetChatbot, REFUSAL_MESSAGE
from src.data_loader import load_dataset
from src.embeddings import EmbeddingService
from src.retrieval import Retriever
from src.vector_store import FAISSVectorStore

load_dotenv()

_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
_HAS_LIVE_KEY = _API_KEY not in {"", "your_api_key", "your_groq_api_key_here"}
PROJECT_ROOT = Path(__file__).resolve().parent.parent


pytestmark = pytest.mark.skipif(
    not _HAS_LIVE_KEY,
    reason="GROQ_API_KEY is not configured; skipping live Groq API tests.",
)


@pytest.fixture(scope="module")
def live_chatbot() -> DatasetChatbot:
    dataset = load_dataset(PROJECT_ROOT / "data" / "college_faq.csv")
    service = EmbeddingService(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    store = FAISSVectorStore()
    vectors = service.embed_texts([r.searchable_text for r in dataset.records])
    store.build_index(vectors, dataset.records)
    retriever = Retriever(embedding_service=service, vector_store=store, top_k=3)
    return DatasetChatbot(retriever=retriever)


def test_live_factual_question(live_chatbot: DatasetChatbot) -> None:
    response = live_chatbot.ask("What is the minimum attendance requirement for exams?")
    assert response.error is None
    assert response.used_llm is True
    assert "75" in response.answer


def test_live_out_of_dataset_refusal(live_chatbot: DatasetChatbot) -> None:
    response = live_chatbot.ask("What is the current price of Bitcoin in USD?")
    assert response.error is None
    assert response.answer == REFUSAL_MESSAGE
    assert response.is_refusal is True

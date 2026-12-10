"""DatasetGPT core RAG package."""

from src.chatbot import ChatResponse, DatasetChatbot, REFUSAL_MESSAGE, SYSTEM_PROMPT
from src.data_loader import DatasetLoadResult, DatasetValidationError, FAQRecord, load_dataset
from src.embeddings import EmbeddingError, EmbeddingService
from src.retrieval import RetrievalResult, Retriever
from src.vector_store import FAISSVectorStore, SearchResult, VectorStoreError

__all__ = [
    "ChatResponse",
    "DatasetChatbot",
    "DatasetLoadResult",
    "DatasetValidationError",
    "EmbeddingError",
    "EmbeddingService",
    "FAISSVectorStore",
    "FAQRecord",
    "REFUSAL_MESSAGE",
    "RetrievalResult",
    "Retriever",
    "SYSTEM_PROMPT",
    "SearchResult",
    "VectorStoreError",
    "load_dataset",
]

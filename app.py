"""Streamlit web application for DatasetGPT – RAG-Based Dataset Chatbot."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

from src.chatbot import ChatResponse, DatasetChatbot, DEFAULT_GROQ_MODEL, REFUSAL_MESSAGE
from src.data_loader import DatasetLoadResult, DatasetValidationError, load_dataset
from src.embeddings import EmbeddingError, EmbeddingService
from src.retrieval import DEFAULT_RELEVANCE_THRESHOLD, DEFAULT_TOP_K, Retriever
from src.vector_store import FAISSVectorStore

load_dotenv()

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "data" / "college_faq.csv"

EXAMPLE_QUESTIONS = [
    "What is the minimum attendance requirement for end-semester exams?",
    "What is the annual tuition fee for B.Tech and how are scholarships awarded?",
    "How many books can an undergraduate student borrow from the library?",
    "What is the hostel curfew time and annual hostel fee?",
    "Who won the FIFA World Cup in 2022?",
]


def _inject_custom_styles() -> None:
    """Apply clean, modern styling to the Streamlit dashboard."""
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
            color: #f8fafc;
            padding: 1.4rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            border: 1px solid #334155;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
        }
        .main-header h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #cbd5e1;
            font-size: 1rem;
        }
        .badge-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-top: 0.85rem;
        }
        .tech-badge {
            background: rgba(56, 189, 248, 0.15);
            color: #7dd3fc;
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .category-pill {
            display: inline-block;
            background: #e2e8f0;
            color: #1e293b;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            margin: 0.15rem 0.2rem 0.15rem 0;
        }
        .source-card {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 4px solid #2563eb;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.6rem;
            color: #0f172a;
        }
        .source-meta {
            font-size: 0.82rem;
            font-weight: 600;
            color: #1e40af;
            margin-bottom: 0.35rem;
        }
        .status-pill-ready {
            color: #15803d;
            font-weight: 700;
        }
        .status-pill-warn {
            color: #b45309;
            font-weight: 700;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading SentenceTransformer model (all-MiniLM-L6-v2)...")
def get_embedding_service() -> EmbeddingService:
    """Load and cache the SentenceTransformer embedding service across Streamlit reruns."""
    service = EmbeddingService(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    _ = service.model
    return service


def _build_index_from_dataset(
    load_result: DatasetLoadResult, embedding_service: EmbeddingService
) -> FAISSVectorStore:
    """Embed cleaned dataset records and build a fresh FAISS cosine-similarity index."""
    store = FAISSVectorStore()
    if load_result.valid_count == 0:
        return store

    texts = [rec.searchable_text for rec in load_result.records]
    embeddings = embedding_service.embed_texts(texts)
    store.build_index(embeddings, load_result.records)
    return store


def _initialize_session_state(embedding_service: EmbeddingService) -> None:
    """Initialize dataset, FAISS vector store, and chat history once per session."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "relevance_threshold" not in st.session_state:
        st.session_state.relevance_threshold = float(
            os.getenv("RELEVANCE_THRESHOLD", DEFAULT_RELEVANCE_THRESHOLD)
        )

    if "dataset_signature" not in st.session_state:
        st.session_state.dataset_signature = None

    if "dataset_result" not in st.session_state or "vector_store" not in st.session_state:
        try:
            default_result = load_dataset(DEFAULT_DATASET_PATH)
            store = _build_index_from_dataset(default_result, embedding_service)
            st.session_state.dataset_result = default_result
            st.session_state.vector_store = store
            st.session_state.dataset_status = (
                "Indexed & Ready" if store.ntotal > 0 else "Empty Dataset"
            )
            st.session_state.dataset_signature = f"default:{DEFAULT_DATASET_PATH.name}"
            st.session_state.dataset_error = None
        except (DatasetValidationError, EmbeddingError) as exc:
            st.session_state.dataset_result = None
            st.session_state.vector_store = FAISSVectorStore()
            st.session_state.dataset_status = "Load Error"
            st.session_state.dataset_error = str(exc)


def _handle_uploaded_dataset(
    uploaded_file: Any, embedding_service: EmbeddingService
) -> None:
    """Validate, clean, embed, and rebuild the FAISS index when a new file is uploaded."""
    raw_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(raw_bytes).hexdigest()[:16]
    signature = f"upload:{uploaded_file.name}:{file_hash}"

    if st.session_state.get("dataset_signature") == signature:
        return

    with st.spinner(f"Validating and indexing '{uploaded_file.name}'..."):
        try:
            load_result = load_dataset(uploaded_file, file_name=uploaded_file.name)
            store = _build_index_from_dataset(load_result, embedding_service)

            st.session_state.dataset_result = load_result
            st.session_state.vector_store = store
            st.session_state.dataset_signature = signature
            st.session_state.dataset_error = None
            st.session_state.dataset_status = (
                "Indexed & Ready" if store.ntotal > 0 else "Empty Dataset"
            )
            st.session_state.messages = []
            st.sidebar.success(
                f"Indexed {store.ntotal} records from '{uploaded_file.name}'."
            )
        except (DatasetValidationError, EmbeddingError) as exc:
            st.session_state.dataset_error = str(exc)
            st.sidebar.error(f"Upload failed: {exc}")


def _reset_to_default_dataset(embedding_service: EmbeddingService) -> None:
    """Reload and re-index the bundled sample college FAQ dataset."""
    with st.spinner("Restoring default College FAQ dataset..."):
        default_result = load_dataset(DEFAULT_DATASET_PATH)
        store = _build_index_from_dataset(default_result, embedding_service)
        st.session_state.dataset_result = default_result
        st.session_state.vector_store = store
        st.session_state.dataset_signature = f"default:{DEFAULT_DATASET_PATH.name}"
        st.session_state.dataset_error = None
        st.session_state.dataset_status = (
            "Indexed & Ready" if store.ntotal > 0 else "Empty Dataset"
        )
        st.session_state.messages = []


def _serialize_chat_history(messages: list[dict[str, Any]]) -> str:
    """Serialize conversation history to downloadable JSON without sensitive values."""
    export_payload = {
        "exported_at": datetime.now().isoformat(timespec="seconds"),
        "dataset": (
            st.session_state.dataset_result.dataset_name
            if st.session_state.get("dataset_result")
            else "None"
        ),
        "conversation": [
            {
                "role": msg["role"],
                "content": msg["content"],
                "sources": msg.get("sources", []),
                "error": msg.get("error"),
            }
            for msg in messages
        ],
    }
    return json.dumps(export_payload, indent=2)


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Render retrieved source records and cosine similarity scores for verification."""
    if not sources:
        return

    with st.expander(f"Retrieved Source Records ({len(sources)})", expanded=True):
        for src in sources:
            st.markdown(
                f"""
                <div class="source-card">
                    <div class="source-meta">
                        Rank #{src['rank']} &nbsp;|&nbsp;
                        ID: {src['id']} (Row {src['source_row']}) &nbsp;|&nbsp;
                        Category: {src['category']} &nbsp;|&nbsp;
                        Cosine Similarity: {src['score']:.4f}
                    </div>
                    <div><strong>Q:</strong> {src['question']}</div>
                    <div style="margin-top:0.25rem;"><strong>A:</strong> {src['answer']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _process_user_question(question: str, chatbot: DatasetChatbot) -> None:
    """Run retrieval + grounded response generation and append results to chat history."""
    cleaned = question.strip()
    if not cleaned:
        return

    st.session_state.messages.append({"role": "user", "content": cleaned})

    with st.spinner("Searching dataset and generating grounded response..."):
        response: ChatResponse = chatbot.ask(
            question=cleaned,
            relevance_threshold=st.session_state.relevance_threshold,
        )

    sources_payload = [
        {
            "rank": item.rank,
            "id": item.record.record_id,
            "source_row": item.record.source_row,
            "category": item.record.category,
            "question": item.record.question,
            "answer": item.record.answer,
            "score": item.score,
        }
        for item in response.retrieval.retrieved_records
    ]

    if response.error:
        assistant_content = (
            "Relevant dataset records were retrieved, but the Groq LLM could not generate "
            "a final response."
        )
    else:
        assistant_content = response.answer

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": assistant_content,
            "sources": sources_payload,
            "is_refusal": response.is_refusal,
            "top_score": response.retrieval.top_score,
            "threshold": response.retrieval.threshold,
            "used_llm": response.used_llm,
            "error": response.error,
        }
    )


def main() -> None:
    """Render the DatasetGPT Streamlit application."""
    st.set_page_config(
        page_title="DatasetGPT | RAG Dataset Chatbot",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_styles()

    try:
        embedding_service = get_embedding_service()
    except EmbeddingError as exc:
        st.error(f"Failed to initialize embedding model: {exc}")
        st.stop()

    _initialize_session_state(embedding_service)

    top_k = int(os.getenv("TOP_K", DEFAULT_TOP_K))
    retriever = Retriever(
        embedding_service=embedding_service,
        vector_store=st.session_state.vector_store,
        top_k=top_k,
        relevance_threshold=st.session_state.relevance_threshold,
    )
    chatbot = DatasetChatbot(retriever=retriever)

    # --- Sidebar: Upload, Dataset Information, Controls ---
    with st.sidebar:
        st.header("Dataset Management")
        uploaded_file = st.file_uploader(
            "Upload Custom Dataset (CSV or JSON)",
            type=["csv", "json"],
            help="Dataset must contain 'Question' and 'Answer' columns (ID & Category optional).",
        )
        if uploaded_file is not None:
            _handle_uploaded_dataset(uploaded_file, embedding_service)

        if (
            st.session_state.get("dataset_signature")
            and not str(st.session_state.dataset_signature).startswith("default:")
        ):
            if st.button("Restore Sample College FAQ", use_container_width=True):
                _reset_to_default_dataset(embedding_service)
                st.rerun()

        st.divider()
        st.subheader("Dataset Information")
        dataset_result: DatasetLoadResult | None = st.session_state.get("dataset_result")
        vector_store: FAISSVectorStore = st.session_state.vector_store

        if dataset_result is not None:
            st.markdown(f"**Dataset Name:** `{dataset_result.dataset_name}`")
            col1, col2 = st.columns(2)
            col1.metric("Total Records", dataset_result.raw_count)
            col2.metric("Indexed Records", vector_store.ntotal)

            status_text = st.session_state.get("dataset_status", "Unknown")
            status_class = (
                "status-pill-ready" if vector_store.ntotal > 0 else "status-pill-warn"
            )
            st.markdown(
                f"**Dataset Status:** <span class='{status_class}'>{status_text}</span>",
                unsafe_allow_html=True,
            )

            if dataset_result.duplicates_removed or dataset_result.missing_removed:
                st.caption(
                    f"Cleaned: {dataset_result.duplicates_removed} duplicate(s), "
                    f"{dataset_result.missing_removed} incomplete row(s) removed."
                )

            if dataset_result.categories:
                st.markdown("**Available Categories:**")
                pills_html = "".join(
                    f"<span class='category-pill'>{cat}</span>"
                    for cat in dataset_result.categories
                )
                st.markdown(pills_html, unsafe_allow_html=True)
        else:
            st.warning("No dataset loaded.")

        if st.session_state.get("dataset_error"):
            st.error(st.session_state.dataset_error)

        st.divider()
        st.subheader("RAG Settings")
        st.session_state.relevance_threshold = st.slider(
            "Relevance Threshold (Cosine)",
            min_value=0.10,
            max_value=0.90,
            value=float(st.session_state.relevance_threshold),
            step=0.05,
            help="Questions below this top similarity score return the refusal response without calling the LLM.",
        )

        llm_status = (
            "Configured"
            if chatbot.is_configured
            else "Not Configured (Add GROQ_API_KEY in .env)"
        )
        st.caption(f"Embedding: `{embedding_service.model_name}`")
        st.caption(f"Groq Model: `{chatbot.model_name or DEFAULT_GROQ_MODEL}`")
        st.caption(f"Groq API Status: **{llm_status}**")

        st.divider()
        col_clear, col_dl = st.columns(2)
        with col_clear:
            if st.button("Clear Chat", use_container_width=True):
                st.session_state.messages = []
                st.rerun()
        with col_dl:
            st.download_button(
                label="Export Chat",
                data=_serialize_chat_history(st.session_state.messages),
                file_name="datasetgpt_chat_history.json",
                mime="application/json",
                use_container_width=True,
                disabled=len(st.session_state.messages) == 0,
            )

    # --- Main Dashboard ---
    st.markdown(
        """
        <div class="main-header">
            <h1>DatasetGPT</h1>
            <p>RAG-Based Dataset Question Answering System</p>
            <div class="badge-row">
                <span class="tech-badge">all-MiniLM-L6-v2</span>
                <span class="tech-badge">FAISS Cosine Search</span>
                <span class="tech-badge">Groq Llama</span>
                <span class="tech-badge">Strict Grounding &amp; Refusal Gate</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not chatbot.is_configured:
        st.info(
            "Groq API key is not configured in `.env`. Semantic retrieval, threshold gating, "
            "and out-of-dataset refusal work offline; add `GROQ_API_KEY` to `.env` for live "
            "Llama answer synthesis."
        )

    # Example Questions bar
    with st.expander("Example Questions (Click to Ask)", expanded=len(st.session_state.messages) == 0):
        cols = st.columns(len(EXAMPLE_QUESTIONS))
        for idx, sample_q in enumerate(EXAMPLE_QUESTIONS):
            if cols[idx].button(sample_q, key=f"example_q_{idx}", use_container_width=True):
                _process_user_question(sample_q, chatbot)
                st.rerun()

    # Render Chat History
    if not st.session_state.messages:
        st.markdown(
            f"> Ask any question about the loaded dataset below. If the answer is not present "
            f"above the relevance threshold (`{st.session_state.relevance_threshold:.2f}`), "
            f"the chatbot will strictly respond: *\"{REFUSAL_MESSAGE}\"*"
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("error"):
                    st.error(msg["error"])
                if msg.get("is_refusal"):
                    st.caption(
                        f"Grounded Refusal | Top Similarity: {msg.get('top_score', 0.0):.4f} "
                        f"< Threshold: {msg.get('threshold', 0.45):.2f}"
                    )
                elif not msg.get("error"):
                    st.caption(
                        f"Grounded Answer | Top Similarity: {msg.get('top_score', 0.0):.4f} "
                        f">= Threshold: {msg.get('threshold', 0.45):.2f}"
                    )
                _render_sources(msg.get("sources", []))

    # Chat Input
    user_input = st.chat_input("Ask a question grounded in the dataset...")
    if user_input:
        _process_user_question(user_input, chatbot)
        st.rerun()


if __name__ == "__main__":
    main()

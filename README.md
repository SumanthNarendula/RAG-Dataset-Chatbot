# DatasetGPT – RAG-Based Dataset Chatbot

## 1. Project Overview

**DatasetGPT** is a modular, beginner-friendly Retrieval-Augmented Generation (RAG) chatbot built with Python, Pandas, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, Groq Llama models, and Streamlit. It answers user questions **strictly** using records from a supplied or uploaded CSV/JSON dataset and refuses to answer when the dataset lacks relevant evidence.

## 2. Project Objectives

- Ground every chatbot answer strictly in retrieved CSV or JSON dataset records.
- Prevent LLM general-knowledge fallback and hallucination through multi-layer controls (similarity threshold gating, context-only prompting, and source citation display).
- Return the exact refusal string whenever relevant information is unavailable:
  > `I could not find this information in the provided dataset.`
- Support interactive dataset uploads (CSV and JSON) with automatic cleaning, re-embedding, and FAISS index rebuilding.

## 3. Technology Stack

| Component | Technology |
| --- | --- |
| Programming Language | Python 3.11 |
| Dataset Loading & Cleaning | Pandas (`pandas`) |
| Text Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector Similarity Search | FAISS (`faiss-cpu`, `IndexFlatIP` cosine similarity) |
| LLM Integration | Groq Python SDK (`groq`) with Llama models (`llama-3.3-70b-versatile`) |
| Web Interface | Streamlit (`streamlit`) |
| Configuration Management | `python-dotenv` |
| Testing | `pytest` |

## 4. Architecture

```mermaid
flowchart LR
    A["CSV / JSON Dataset"] --> B["data_loader.py<br/>Validate, Clean, Deduplicate"]
    B --> C["embeddings.py<br/>all-MiniLM-L6-v2 + L2 Norm"]
    C --> D["vector_store.py<br/>FAISS IndexFlatIP"]
    Q["User Question"] --> E["retrieval.py<br/>Embed Query & Top-3 Search"]
    D --> E
    E -->|"Top Score < Threshold"| R["Exact Refusal Message<br/>(No LLM Call)"]
    E -->|"Top Score >= Threshold"| G["chatbot.py<br/>Groq Llama + Strict System Prompt"]
    G --> UI["app.py<br/>Streamlit Answer + Source Cards"]
    R --> UI
```

## 5. Folder Structure

```text
DatasetGPT/
│
├── data/
│   └── college_faq.csv        # 54 illustrative College FAQ records across 12 categories
│
├── src/
│   ├── __init__.py            # Package exports
│   ├── data_loader.py         # CSV/JSON loading, schema validation, deduplication, cleaning
│   ├── embeddings.py          # all-MiniLM-L6-v2 wrapper with L2 normalization
│   ├── vector_store.py        # FAISS IndexFlatIP cosine similarity index & rebuild support
│   ├── retrieval.py           # Top-3 semantic search & configurable relevance threshold gate
│   └── chatbot.py             # Groq SDK client, grounding prompt, refusal & error handling
│
├── tests/
│   ├── test_offline.py        # Offline unit & integration tests (mocked Groq SDK)
│   └── test_live_groq.py      # Live Groq API tests (auto-skipped if GROQ_API_KEY is unset)
│
├── screenshots/               # Captured Streamlit application screenshots
├── app.py                     # Streamlit dashboard & chat UI
├── pytest.ini                 # Pytest path configuration
├── requirements.txt           # Project dependencies
├── .env.example               # Example environment configuration
├── .gitignore                 # Git ignore rules (.env, .venv, caches)
├── README.md                  # Project documentation
└── test_report.md             # Evaluation report with 13 test cases
```

## 6. Installation Instructions

Clone or download the repository into `d:\DatasetGPT`, then open **Windows Command Prompt (`cmd`)** inside the project folder:

```cmd
cd /d d:\DatasetGPT
```

## 7. Python Environment Setup

Create and activate a Python 3.11 virtual environment:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

## 8. Dependency Installation

Upgrade `pip` and install all dependencies from `requirements.txt`:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 9. Groq API Key Configuration

1. Obtain an API key from [Groq Console](https://console.groq.com/keys).
2. Copy `.env.example` to `.env`:

```cmd
copy .env.example .env
```

3. Edit `.env` and fill in your key and preferred Groq Llama model:

```env
GROQ_API_KEY=your_actual_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile
EMBEDDING_MODEL=all-MiniLM-L6-v2
RELEVANCE_THRESHOLD=0.45
TOP_K=3
```

> **Security Note:** Never commit `.env` or hardcode API keys in source files. `.gitignore` excludes `.env` by default.

## 10. Application Execution Commands

Run the Streamlit application from the activated virtual environment:

```cmd
streamlit run app.py
```

Or without activating the environment:

```cmd
.venv\Scripts\streamlit.exe run app.py
```

Open your browser to `http://localhost:8501`.

## 11. Dataset Upload Instructions

1. In the left sidebar under **Dataset Management**, click **Browse files** (or drag and drop a `.csv` or `.json` file).
2. **Required columns:** `Question` and `Answer` (case-insensitive).
3. **Optional columns:** `ID` (auto-generated as `REC-001`, etc. if omitted) and `Category` (defaults to `General` if omitted).
4. **Supported JSON formats:**
   - JSON array of record objects: `[{"ID": "1", "Category": "Fees", "Question": "...", "Answer": "..."}]`
   - JSON object wrapping a list under `"records"`, `"data"`, `"items"`, `"faqs"`, or `"rows"`
   - JSON Lines (`.json` with one JSON object per line)
5. Upon upload, DatasetGPT automatically cleans incomplete/duplicate rows, generates normalized embeddings, rebuilds the FAISS index, and updates the sidebar metrics. Click **Restore Sample College FAQ** anytime to switch back to `data/college_faq.csv`.

## 12. Example Questions and Answers

Using the bundled illustrative `data/college_faq.csv` dataset (54 records):

| Question Type | Example Question | Expected Grounded Behavior |
| --- | --- | --- |
| Direct Factual | *What is the minimum attendance requirement to appear in end-semester exams?* | Retrieves `FAQ-024` (75% attendance in theory and lab separately) and answers strictly from context. |
| Paraphrased | *How many library books can an undergraduate student check out at a time?* | Retrieves `FAQ-044` (up to 4 books for 14 days). |
| Multi-Record | *What is the B.Tech annual tuition fee and what are the annual hostel and mess charges?* | Combines `FAQ-015` (INR 145000 tuition) and `FAQ-034` (INR 68000 non-AC / INR 92000 AC + INR 42000 mess). |
| Out-of-Dataset | *Who won the FIFA World Cup in 2022?* | Below threshold (`0.1346 < 0.45`); responds strictly: `I could not find this information in the provided dataset.` |

## 13. Testing Instructions

Run syntax checks and the automated `pytest` suite:

```cmd
.venv\Scripts\python.exe -m py_compile app.py src\__init__.py src\data_loader.py src\embeddings.py src\vector_store.py src\retrieval.py src\chatbot.py
.venv\Scripts\pytest.exe -v
```

- `tests/test_offline.py` runs completely offline (12 tests covering data cleaning, embeddings, FAISS rebuild, threshold gating, refusal without LLM calls, and mocked Groq SDK error handling).
- `tests/test_live_groq.py` automatically runs 2 live Groq integration tests once `GROQ_API_KEY` is configured in `.env`.
- See [test_report.md](test_report.md) for the full 13-question evaluation report.

## 14. Screenshots

### Main Dashboard (`college_faq.csv` indexed with 54 records across 12 categories)
![Main Dashboard](screenshots/01_dashboard_home.png)

### Grounded Semantic Retrieval & Source Verification Cards
![Grounded Retrieval](screenshots/02_grounded_retrieval_sources.png)

### Out-of-Dataset Threshold Gate & Exact Refusal Response
![Out-of-Dataset Refusal](screenshots/03_out_of_dataset_refusal.png)

### Custom JSON Dataset Upload & Automatic FAISS Re-Indexing
![Custom Dataset Upload](screenshots/04_custom_dataset_upload.png)

## 15. Known Limitations and Future Improvements

- **Grounding Guarantee Caveat:** Combining similarity thresholding, context-only prompting, and source citation drastically reduces hallucinations, but no prompt-based LLM guardrail can mathematically guarantee zero hallucinations on every edge case.
- **Dense Bi-Encoder Top-K Limits:** Pure `all-MiniLM-L6-v2` retrieval with `top_k=3` can occasionally miss a target record when multiple records share similar phrasing (observed in `TC-05` of `test_report.md`). Adding hybrid BM25 + dense retrieval or cross-encoder reranking is a natural next step.
- **Single-Turn Context:** Each question is retrieved independently without multi-turn conversational coreference resolution (e.g., follow-up pronouns like *"What about for MBA?"*).
- **Illustrative Sample Data:** `data/college_faq.csv` contains fictional illustrative records for *Greenfield Institute of Technology* and does not represent policies of any real institution.

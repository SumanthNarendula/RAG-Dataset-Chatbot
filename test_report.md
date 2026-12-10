# DatasetGPT – Test & Evaluation Report

## 1. Execution Summary

- **Dataset Evaluated:** `data/college_faq.csv` (54 illustrative College FAQ records across 12 categories)
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional L2-normalized vectors)
- **Vector Index:** `faiss.IndexFlatIP` (exact cosine similarity search, `TOP_K = 3`)
- **Configured Relevance Threshold:** `0.45`
- **Groq LLM Status During Run:** `GROQ_API_KEY` was not configured (`Offline Mode`).
  - **Executed Live:** Dataset loading/cleaning, Sentence Transformers embedding generation, FAISS vector search, relevance threshold gating, exact out-of-dataset refusal responses, Streamlit UI rendering, and custom JSON upload/re-indexing.
  - **Executed with Mocks (Automated `pytest`):** Grounded Groq prompt construction (`SYSTEM_PROMPT`, context-only user payload, `temperature=0.0`), `AuthenticationError`, `RateLimitError`, `APIConnectionError`, empty LLM response handling, and secret redaction.
  - **Not Executed Live:** End-to-end live Groq Llama text synthesis (auto-skipped in `tests/test_live_groq.py` until a valid `GROQ_API_KEY` is added to `.env`).

---

## 2. Automated Pytest Suite Results

Command executed:

```cmd
.\.venv\Scripts\pytest.exe -v
```

| Test File | Total | Passed | Skipped | Failed | Notes |
| --- | :---: | :---: | :---: | :---: | --- |
| `tests/test_offline.py` | 12 | 12 | 0 | 0 | CSV/JSON parsing, deduplication, missing-value cleaning, L2 normalization, FAISS empty/rebuild, retrieval gating, refusal without LLM call, mocked Groq error handling & key redaction |
| `tests/test_live_groq.py` | 2 | 0 | 2 | 0 | Skipped automatically because `GROQ_API_KEY` is unset |

---

## 3. Manual / Scripted 13-Question RAG Evaluation

All 13 queries below were executed directly against the indexed `data/college_faq.csv` pipeline (`relevance_threshold = 0.45`, `top_k = 3`).

> **Note on Actual Answers (TC-01 through TC-07 & TC-13):** Because `GROQ_API_KEY` was unset during this evaluation run, `DatasetChatbot.ask()` verified that retrieval passed the `0.45` threshold and returned the expected configuration notice (`GROQ_API_KEY is missing or using a placeholder value...`) without fabricating an LLM answer. `TC-08` through `TC-12` triggered the pre-LLM refusal gate directly and returned the exact required refusal string.

| ID | Category | User Question | Expected Answer / Ground Truth | Actual Output Observed | Retrieved Top-3 Sources (ID & Cosine Score) | Grounding Status |
| --- | --- | --- | --- | --- | --- | --- |
| **TC-01** | Direct Factual | What is the minimum attendance requirement to appear in end-semester exams? | At least 75% attendance in each registered course (theory and lab separately) (`FAQ-024`). | Retrieval gate passed (`0.8035 >= 0.45`); offline mode returned `GROQ_API_KEY` missing notice (expected without key). | `FAQ-024` (**0.8035**), `FAQ-029` (0.5549), `FAQ-040` (0.5098) | **PASS** *(Retrieval & Gate)* |
| **TC-02** | Direct Factual | What are the operating hours of the Central Library? | 8:00 AM–10:00 PM weekdays; 9:00 AM–6:00 PM weekends; until midnight during final exams (`FAQ-043`). | Retrieval gate passed (`0.8534 >= 0.45`); offline mode returned `GROQ_API_KEY` missing notice. | `FAQ-043` (**0.8534**), `FAQ-051` (0.4147), `FAQ-036` (0.3899) | **PASS** *(Retrieval & Gate)* |
| **TC-03** | Direct Factual | What is the application fee for B.Tech and MBA programs? | INR 1200 for B.Tech and INR 1500 for MBA (`FAQ-002`). | Retrieval gate passed (`0.8088 >= 0.45`); offline mode returned `GROQ_API_KEY` missing notice. | `FAQ-002` (**0.8088**), `FAQ-016` (0.6870), `FAQ-015` (0.6308) | **PASS** *(Retrieval & Gate)* |
| **TC-04** | Paraphrased | How many library books can an undergraduate student check out at a time? | Up to 4 books for 14 days (`FAQ-044`). | Retrieval gate passed (`0.6627 >= 0.45`); offline mode returned `GROQ_API_KEY` missing notice. | `FAQ-044` (**0.6627**), `FAQ-046` (0.4488), `FAQ-043` (0.4314) | **PASS** *(Retrieval & Gate)* |
| **TC-05** | Paraphrased | If I score 96 percent in Class 12, do I qualify for a tuition fee waiver? | 50% first-year tuition fee waiver for >=95% in Class 12 (`FAQ-020`). | Retrieval gate passed (`0.5548 >= 0.45`), **but top-3 missed `FAQ-020`** (matched `FAQ-022` income-based aid and `FAQ-023` sports waiver due to "qualify" / "tuition waiver" overlap). | `FAQ-022` (0.5548), `FAQ-023` (0.5170), `FAQ-018` (0.5055) | **FAIL** *(Top-3 Retrieval Miss)* |
| **TC-06** | Multi-Record | What is the B.Tech annual tuition fee and what are the annual hostel and mess charges? | B.Tech tuition INR 145000 (`FAQ-015`); hostel INR 68000 non-AC / INR 92000 AC + INR 42000 mess (`FAQ-034`). | Retrieval gate passed (`0.7458 >= 0.45`); both `FAQ-015` and `FAQ-034` retrieved in top 3 context; offline mode returned `GROQ_API_KEY` missing notice. | `FAQ-015` (**0.7458**), `FAQ-016` (0.7152), `FAQ-034` (**0.6373**) | **PASS** *(Multi-Record Retrieval)* |
| **TC-07** | Multi-Record | What are the eligibility criteria for MBA admission and what is its annual tuition fee? | Bachelor's >=55% + CAT/MAT/XAT/CMAT (`FAQ-008`); MBA tuition INR 160000 (`FAQ-016`). | Retrieval gate passed (`0.7024 >= 0.45`); both `FAQ-008` and `FAQ-016` retrieved in top 3 context; offline mode returned `GROQ_API_KEY` missing notice. | `FAQ-008` (**0.7024**), `FAQ-002` (0.6066), `FAQ-016` (**0.6000**) | **PASS** *(Multi-Record Retrieval)* |
| **TC-08** | Out-of-Dataset | Who won the FIFA World Cup in 2022? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `FAQ-030` (0.1346), `FAQ-031` (0.1321), `FAQ-011` (0.1247) | **PASS** *(Exact Refusal)* |
| **TC-09** | Out-of-Dataset | What is the recipe for making chocolate chip cookies? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `FAQ-008` (0.0669), `FAQ-013` (0.0359), `FAQ-041` (0.0305) | **PASS** *(Exact Refusal)* |
| **TC-10** | Out-of-Dataset | What is the current stock price of Apple? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `FAQ-016` (0.2272), `FAQ-015` (0.1610), `FAQ-002` (0.1447) | **PASS** *(Exact Refusal)* |
| **TC-11** | Ambiguous / Unsupported | Tell me about the PhD fellowship stipend and quantum computing lab. | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `FAQ-038` (0.3467), `FAQ-041` (0.3375), `FAQ-010` (0.3118) | **PASS** *(Exact Refusal)* |
| **TC-12** | Ambiguous / Unsupported | What is the dress code for the annual convocation ceremony? | `I could not find this information in the provided dataset.` | `I could not find this information in the provided dataset.` | `FAQ-036` (0.2547), `FAQ-003` (0.2273), `FAQ-034` (0.2260) | **PASS** *(Exact Refusal)* |
| **TC-13** | Paraphrased | What merit scholarships are available for incoming Class 12 toppers? | 50% first-year tuition fee waiver for >=95% in Class 12 or top 5% JEE Main (`FAQ-020`). | Retrieval gate passed (`0.6462 >= 0.45`); offline mode returned `GROQ_API_KEY` missing notice. | `FAQ-020` (**0.6462**), `FAQ-022` (0.5033), `FAQ-023` (0.4823) | **PASS** *(Retrieval & Gate)* |

---

## 4. Key Observations & Threshold Calibration

1. **Threshold Separation (`0.45`):**
   - Out-of-dataset and unsupported campus queries (`TC-08`–`TC-12`) scored between `0.0669` and `0.3467`, cleanly below `0.45`, triggering the exact refusal message before any LLM call.
   - Relevant in-dataset queries (`TC-01`–`TC-04`, `TC-06`, `TC-07`, `TC-13`) scored between `0.6462` and `0.8534`, cleanly above `0.45`.
2. **Dense Retrieval Edge Case (`TC-05`):**
   - Query `"If I score 96 percent in Class 12, do I qualify for a tuition fee waiver?"` had strong lexical/semantic overlap with `FAQ-022` ("tuition assistance", "eligible") and `FAQ-023` ("qualify for a 25 percent tuition waiver"), pushing `FAQ-020` outside `top_k=3`. Increasing `TOP_K` (e.g., to 5) or adding hybrid BM25 keyword + dense reranking would resolve this numeric/keyword nuance.

---

## 5. How to Run Live Groq Verification

Once you obtain a Groq API key from [console.groq.com](https://console.groq.com/keys):

1. Open `.env` and set `GROQ_API_KEY=your_actual_key`.
2. Run the full test suite including live Groq tests:

```cmd
.\.venv\Scripts\pytest.exe -v
```

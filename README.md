# Mini RAG — Grounded Knowledge Assistant

A production-oriented **Retrieval-Augmented Generation (RAG)** application built with **React + Vite + Tailwind CSS v4** on the frontend and **Python + FastAPI + Uvicorn** on the backend. It ingests pasted plain text and PDF documents, splits them into token-aware chunks, indexes **3072-dimensional Google Gemini embeddings** into **Qdrant Cloud**, diversifies candidates with **Maximal Marginal Relevance (MMR)**, reranks results via **Cohere Rerank**, and generates strictly grounded, cited answers using **Groq**.

---

## Features

- **Multi-Source Ingestion**: Paste plain text or upload PDF files (`.pdf`, validated by extension, MIME type, magic header, and size limit) with safe duplicate-filename isolation.
- **Token-Aware Chunking**: Uses `tiktoken` (`cl100k_base`) targeting `1,000` tokens per chunk with `120`-token (`12%`) sentence-aligned overlap and heading/section preservation.
- **Hosted Vector Storage**: Indexes vectors and metadata payloads in Qdrant Cloud (`COSINE` distance, `3072` dimensions, `document_id` `KEYWORD` payload index) with rollback-safe transaction ordering.
- **Hybrid Retrieval & Reranking**: Top-K vector search (`RETRIEVAL_TOP_K=10`) -> MMR diversification (`MMR_LAMBDA=0.7`) -> Cohere `rerank-v3.5` (`FINAL_CONTEXT_K=5`).
- **Grounded Generation & Citations**: Uses Groq (`openai/gpt-oss-120b`) with untrusted-context XML delimiting, deterministic chunk-derived citations, and a relevance-score no-answer guardrail (`MIN_RELEVANCE_SCORE=0.15`).
- **Observability & Transparency**: Displays retrieved/reranked counts, retrieval and total durations, provider-reported token usage, clearly labeled cost estimates, and dynamic non-secret runtime status (`GET /api/system/status`).

---

## Live Demo & Production Verification

- **Frontend (Vercel)**: https://mini-rag-ai-knowledge-assistant.vercel.app/
- **Backend Health (Render)**: https://mini-rag-backend-3iju.onrender.com/api/health
- **Backend Status (Render)**: https://mini-rag-backend-3iju.onrender.com/api/system/status

> [!NOTE]
> Hosted vectors and chunk payloads are stored separately in **Qdrant Cloud**, while document metadata JSON, chunk cache, and uploaded PDF files live on Render's local filesystem (`DATA_DIR`). Because Render free-tier local filesystem storage is ephemeral, local metadata and uploaded files may not survive restarts, spin-downs, or redeploys (so `GET /api/documents` and local `DELETE`/chunk lookups reset across restarts).

### Production Verification

Verified in live manual testing against the deployed Vercel frontend and Render backend using live Gemini, Qdrant Cloud, Cohere, and Groq services:

- **Text ingestion & factual retrieval**: Pasted text documents ingested cleanly and retrieved factual answers from indexed chunks.
- **Multi-fact question answering**: Multi-fact questions synthesized accurate, context-grounded answers across retrieved evidence.
- **Insufficient-information / no-answer handling**: Unanswerable or out-of-scope queries triggered the no-answer guardrail and returned the safe fallback message without fabricating details.
- **PDF upload, extraction, indexing & retrieval**: Uploaded `.pdf` documents extracted text via `pypdf`, indexed embeddings in Qdrant Cloud, and supported grounded Q&A.
- **Citations, reranking, latency & cost metrics**: Responses displayed deterministic `[Source N]` citations with source snippets, Cohere reranking scores, retrieval/total latency timings, and Groq token usage / estimated cost metrics.

---

## Architecture Diagram

```mermaid
flowchart TD
    UI["React + Vite Frontend (Chat, KB, Documents, Status)"] -->|"HTTP /api/*"| API["FastAPI Backend (Uvicorn)"]
    API -->|"Extract & Clean"| Chunk["ChunkingService (tiktoken cl100k_base)"]
    Chunk -->|"RETRIEVAL_DOCUMENT"| Gemini["Google Gemini (gemini-embedding-001, 3072d)"]
    Gemini -->|"Upsert Vectors + Payloads"| Qdrant["Qdrant Cloud (mini_rag_chunks, COSINE)"]
    API -->|"User Question"| QEmbed["Google Gemini (RETRIEVAL_QUERY)"]
    QEmbed -->|"Top-K Search (with_vectors)"| Qdrant
    Qdrant -->|"Candidate Pool"| MMR["MMR Diversification (lambda=0.7)"]
    MMR -->|"Diversified Candidates"| Cohere["Cohere Rerank (rerank-v3.5)"]
    Cohere -->|"Top Final-K >= 0.15"| Groq["Groq LLM (openai/gpt-oss-120b)"]
    Cohere -->|"< 0.15 or Empty"| Guard["No-Answer Guardrail (Skip LLM)"]
    Groq -->|"Answer + Chunk Citations"| UI
    Guard -->|"Insufficient Context Response"| UI
```

---

## Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | React 19, Vite 6, Tailwind CSS v4 (`@tailwindcss/vite`) |
| **Backend** | Python 3.13, FastAPI, Uvicorn, Pydantic v2, `python-dotenv` |
| **PDF & Tokenization** | `pypdf` (`7.2.0`), `tiktoken` (`0.14.0`, `cl100k_base`) |
| **Embeddings** | Google GenAI SDK (`google-genai 3.6.1`, `gemini-embedding-001`) |
| **Vector Database** | Qdrant Cloud (`qdrant-client 1.20.0`) |
| **Reranker** | Cohere SDK (`cohere 7.3.2`, `ClientV2`, `rerank-v3.5`) |
| **LLM** | Groq SDK (`groq 1.7.0`, `openai/gpt-oss-120b`) |

---

## Complete Data Flow

1. **Ingestion Pipeline**:
   `Document Input (Text / PDF)` -> `Text Extraction (pypdf)` -> `Whitespace Cleaning` -> `Token-Aware Chunking` -> `Gemini Batch Embeddings (RETRIEVAL_DOCUMENT)` -> `Qdrant Cloud Upsert` -> `Local Metadata & Chunk JSON Persistence (status="indexed")`.
   If embedding or Qdrant upsert fails, local metadata/chunks and temporary PDF uploads are rolled back so no half-ingested records remain.
2. **Query Pipeline**:
   `User Question` -> `Gemini Query Embedding (RETRIEVAL_QUERY)` -> `Qdrant Similarity Search (Top-K=10, with vectors)` -> `MMR Diversification` -> `Cohere Rerank (Final-K=5)` -> `No-Answer Relevance Gate` -> `Groq Grounded Prompt` -> `Deterministic Citations + Usage/Cost Metrics`.

See [docs/architecture.md](docs/architecture.md) for detailed component boundaries and rollback rules.

---

## Chunking & Overlap Strategy

Implemented in `backend/app/services/chunking_service.py` and `backend/app/utils/text_cleaner.py`:

- **Tokenizer**: `tiktoken` (`cl100k_base`), configured via `TOKENIZER_ENCODING`.
- **Target & Overlap**: `CHUNK_SIZE_TOKENS=1000` (assessment target: `800–1,200`) and `CHUNK_OVERLAP_TOKENS=120` (`12%` overlap, within `10–15%`).
- **Structure Preservation**:
  - `clean_text()` normalizes line endings and collapses excess whitespace while preserving paragraph breaks, Markdown headings, and lists.
  - Paragraphs fitting within the token budget stay intact; oversized paragraphs split on sentence boundaries (with a UTF-8-safe token-window fallback if a single sentence exceeds `CHUNK_SIZE_TOKENS`).
  - Detected headings annotate `section`; chunks spanning a section transition record `"Section A / Section B"`.
  - Consecutive chunks overlap by backing up to a sentence/word boundary approximately `120` tokens before the prior chunk end.
- **Chunk Metadata**: `chunk_id`, `document_id`, `document_title`, `source`, `section`, `chunk_index`, `start_position`, `end_position`, `token_count`, `text`.

---

## Embedding Model & Vector Dimensions

Implemented in `backend/app/services/embedding_service.py`:

- **Model**: `gemini-embedding-001` via `google-genai` (`client.models.embed_content`).
- **Dimensions**: `3072` (`GEMINI_EMBEDDING_DIMENSIONS=3072`, validated on every returned vector).
- **Task Types**: `RETRIEVAL_DOCUMENT` (with document title) during ingestion and `RETRIEVAL_QUERY` during search.
- **Resilience**: Batching (`GEMINI_EMBEDDING_BATCH_SIZE=50`), exponential backoff retries on HTTP `429` / `5xx`, immediate configuration failure on `400`/`401`/`403`/`404`, and key redaction on errors.

---

## Qdrant Schema

Implemented in `backend/app/services/vector_store.py`:

- **Collection**: `mini_rag_chunks` (`QDRANT_COLLECTION_NAME`), created automatically if missing.
- **Vector Params**: `size = 3072`, `distance = Distance.COSINE`.
- **Payload Index**: `document_id` indexed as `PayloadSchemaType.KEYWORD` for filtered deletions and scoped searches.
- **Point ID**: `chunk_id` (UUID4) for idempotent upserts.
- **Stored Payload Fields**: `chunk_id`, `document_id`, `document_title`, `source`, `section`, `chunk_index`, `token_count`, `text`.
- **No Local Fallback**: Local `:memory:` or disk-backed Qdrant paths are explicitly rejected so Qdrant Cloud failures never fail silently.

---

## Retrieval, MMR & Reranking

Implemented in `backend/app/utils/mmr.py`, `backend/app/services/reranker_service.py`, and `backend/app/services/retrieval_service.py`:

1. **Top-K Retrieval**: Fetches up to `RETRIEVAL_TOP_K=10` candidates from Qdrant with `with_vectors=True`.
2. **Maximal Marginal Relevance (MMR)**:
   $$\text{MMR}(d_i) = \lambda \cdot \text{Sim}(q, d_i) - (1 - \lambda) \cdot \max_{d_j \in S} \text{Sim}(d_i, d_j)$$
   - `MMR_LAMBDA=0.7` balances query relevance (`70%`) against redundancy penalty (`30%`). Setting `lambda` closer to `1.0` favors pure similarity; lowering it increases diversity.
3. **Cohere Rerank**: Sends the diversified pool to `cohere.ClientV2.rerank` (`rerank-v3.5`, `top_n=FINAL_CONTEXT_K=5`) and orders final chunks by Cohere `relevance_score`.

---

## LLM Answer Generation & Citations

Implemented in `backend/app/utils/prompt_builder.py`, `backend/app/services/llm_service.py`, and `backend/app/services/chat_service.py`:

- **Model**: `openai/gpt-oss-120b` (`131,072` context window, `65,536` max completion tokens) via `Groq.chat.completions.create` using `max_completion_tokens=1024` and `temperature=0.1`.
- **System Prompt Rules**: Enforces strict context-only answering, explicit uncertainty/disagreement reporting, zero invented metadata, inline `[Source N]` citations, and untrusted-data isolation (escaping `<document_text>` / `</retrieved_context>` tags inside chunk text).
- **Deterministic Citations**: Citations (`source_number`, `document_title`, `source`, `section`, `chunk_id`, `relevant_snippet`, `relevance_score`) are constructed strictly from retrieved `RerankedChunk` records—never generated by the LLM.

---

## No-Answer Guardrail

If Qdrant returns `0` matches or the highest Cohere `relevance_score` is below `MIN_RELEVANCE_SCORE` (`0.15`), `ChatService.query` **skips the Groq LLM call** and returns:
- `answered: false`
- `answer: "No relevant information was found in the available documents to answer this question."`
- `citations: []`, `token_usage: null`, `cost_estimate: null`

---

## Token & Cost Estimation

- **Measured Token Usage**: Read directly from Groq's `response.usage` (`prompt_tokens`, `completion_tokens`, `total_tokens`) when an LLM call runs; never fabricated.
- **Estimated Cost**: Calculated **only** for models with published self-serve rates in `GROQ_PUBLISHED_PRICING_PER_1M` (`openai/gpt-oss-120b`: `$0.15` / 1M input, `$0.60` / 1M output; `openai/gpt-oss-20b`: `$0.075` / 1M input, `$0.30` / 1M output) and explicitly flagged with `is_estimate: true` and a disclaimer. Models without published self-serve rates return `cost_estimate: null`.

---

## API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Basic application health status (`status`, `app_name`, `environment`, `version`, `timestamp`) |
| `GET /api/system/status` | Non-secret runtime pipeline configuration and provider readiness booleans (`configured`) |
| `POST /api/documents/ingest` | Ingest pasted plain text (`title`, `text`) |
| `POST /api/documents/upload` | Upload and extract a PDF (`file`, optional `title`) |
| `GET /api/documents` | List ingested documents and metadata |
| `DELETE /api/documents/{document_id}` | Delete vectors from Qdrant Cloud and remove local files |
| `GET /api/documents/{document_id}/chunks` | Development-only (`APP_ENV=development`) chunk inspection |
| `POST /api/retrieval/search` | Run query embedding, Qdrant Top-K, MMR, and Cohere reranking |
| `POST /api/chat/query` | Run full RAG pipeline returning grounded answer, citations, snippets, timing, and usage/cost |

---

## Local Setup Instructions

### Prerequisites
- Python `3.11+` (verified on `3.13.5`)
- Node.js `20+` and `npm` (verified on `v22.17.1`)
- Accounts/keys for Google Gemini, Qdrant Cloud, Cohere, and Groq

### 1. Configure Environment Variables

```powershell
Copy-Item .env.example .env
```

Fill in the secret keys and cluster URL in `.env` (never commit `.env`).

### 2. Backend Setup & Run

```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt

cd backend
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 3. Frontend Setup & Run

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

---

## Environment Variable Reference

All defaults below match `.env.example`. Never commit real credentials.

| Variable | Example / Placeholder | Purpose |
| :--- | :--- | :--- |
| `APP_NAME` | `Mini RAG` | Application title |
| `APP_ENV` | `development` | Enables dev-only `/chunks` inspection when `development` |
| `APP_VERSION` | `0.1.0` | API version string |
| `BACKEND_HOST` / `BACKEND_PORT` | `127.0.0.1` / `8000` | Backend bind address |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed frontend origins |
| `DATA_DIR` | `data` | Local metadata/upload/chunk folder (relative to `backend/`) |
| `MAX_UPLOAD_SIZE_MB` | `10` | Max PDF upload size in MB |
| `TOKENIZER_ENCODING` | `cl100k_base` | `tiktoken` encoding for chunking |
| `CHUNK_SIZE_TOKENS` | `1000` | Target max tokens per chunk |
| `CHUNK_OVERLAP_TOKENS` | `120` | Overlap tokens between consecutive chunks |
| `GEMINI_API_KEY` | `<your-gemini-api-key>` | Google Gemini API key |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Gemini embedding model ID |
| `GEMINI_EMBEDDING_DIMENSIONS` | `3072` | Output vector dimensionality |
| `GEMINI_EMBEDDING_BATCH_SIZE` | `50` | Max texts per embedding request |
| `QDRANT_URL` | `<your-qdrant-cloud-url>` | Qdrant Cloud HTTPS endpoint |
| `QDRANT_API_KEY` | `<your-qdrant-api-key>` | Qdrant Cloud API key |
| `QDRANT_COLLECTION_NAME` | `mini_rag_chunks` | Qdrant collection name |
| `COHERE_API_KEY` | `<your-cohere-api-key>` | Cohere API key |
| `COHERE_RERANK_MODEL` | `rerank-v3.5` | Cohere Rerank model ID |
| `RETRIEVAL_TOP_K` | `10` | Initial Qdrant candidate count |
| `FINAL_CONTEXT_K` | `5` | Max reranked chunks sent to LLM |
| `MMR_LAMBDA` | `0.7` | MMR relevance vs. diversity trade-off (`0.0–1.0`) |
| `GROQ_API_KEY` | `<your-groq-api-key>` | Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat completion model ID |
| `GROQ_TIMEOUT_SECONDS` | `30.0` | Groq request timeout |
| `GROQ_MAX_COMPLETION_TOKENS` | `1024` | Max completion tokens (includes reasoning tokens) |
| `GROQ_TEMPERATURE` | `0.1` | Sampling temperature |
| `MIN_RELEVANCE_SCORE` | `0.15` | Minimum rerank score threshold before invoking LLM |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Frontend API base URL |

---

## Evaluation Methodology & Actual Results

The reproducible evaluation suite lives in `evaluation/`:
- [evaluation/dataset.json](evaluation/dataset.json): 2 corpus documents (`zephyr_spec` plain text + `nimbus_pdf` 2-page PDF) and **6 QA pairs** covering direct text facts, multi-section synthesis, PDF direct/multi-page facts, cross-source citations, and an unanswerable guardrail case.
- [evaluation/run_evaluation.py](evaluation/run_evaluation.py): Ingests the evaluation corpus against live Gemini, Qdrant Cloud, Cohere, and Groq services, evaluates all 6 queries, records automated metrics to [evaluation/results.json](evaluation/results.json), and deletes only its temporary evaluation documents afterward.

```powershell
.\backend\.venv\Scripts\python.exe evaluation\run_evaluation.py --start-server
```

### Measured Live Run Results (`run_tag: eca1f872`)

- **Automated Retrieval & Generation Metrics (Observed)**:
  - Total QA Pairs: `6` (`5` answerable, `1` unanswerable)
  - `mean_precision_at_k`: **`0.60`** (With 2 single-chunk evaluation documents in Qdrant and `FINAL_CONTEXT_K=5`, `k_evaluated=2` returns both chunks: single-document queries yield `Precision@2 = 0.50` and the cross-document query yields `Precision@2 = 1.00`)
  - `mean_recall_at_k`: **`1.00`** (`5/5` answerable pairs retrieved all target documents and sections)
  - `automated_fact_match_rate`: **`1.00`** (NFKC-normalized match against expected fact substrings across all `5` answerable pairs)
  - `citation_accuracy`: **`1.00`** (`5/5` answerable responses returned valid citations traced to expected sources)
  - `no_answer_guardrail_accuracy`: **`1.00`** (`1/1` unanswerable query cleanly skipped the LLM with `answered=false`, `citations=[]`)
  - `mean_total_latency_ms`: **`3755.97 ms`**
- **Human-Judged Answer Quality**:
  - Tracked separately in `evaluation/results.json` under `human_judged_quality` (`faithfulness_1_to_5`, `completeness_1_to_5`, `clarity_1_to_5`, currently `pending_human_review`) and **never synthesized by automated scripts**.

---

## Limitations & Future Improvements

- **Render Free-Tier Ephemeral Local Storage**: Qdrant Cloud vectors and chunk payloads are hosted separately and remain available across backend restarts; however, document metadata (`DATA_DIR/documents/*.json`), chunk cache (`DATA_DIR/chunks/*.json`), and uploaded PDFs (`DATA_DIR/uploads/*.pdf`) reside on Render's ephemeral local filesystem and may not survive container restarts, spin-downs, or redeploys (causing `GET /api/documents` to reset to empty and `DELETE /api/documents/{document_id}` or `/chunks` to return `404` for prior uploads unless a persistent disk or external metadata store is added).
- **Scanned / Image-Only PDFs**: `pypdf` extracts embedded text layers only; OCR support (e.g., Tesseract or multimodal ingestion) is needed for scanned PDFs.
- **Per-User Auth & Multi-Tenancy**: Single-workspace prototype without authentication or tenant isolation on Qdrant payloads.
- **Persistent Conversation History**: Chat turns live in React state (`useChat.js`) and reset on page refresh.
- **Browser Testing Scope**: Manual browser testing of the deployed application was performed successfully across document ingestion, PDF upload, grounded Q&A, citations, and system status; automated browser UI testing (e.g., Playwright or headless Chrome DevTools) was not performed.

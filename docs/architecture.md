# Mini RAG System Architecture

## 1. High-Level Component Architecture

Mini RAG separates client presentation, HTTP orchestration, domain services, external AI/vector providers, and local artifact storage:

- **Frontend (`frontend/src/`)**: React 19 + Vite + Tailwind CSS v4 SPA communicating strictly via `services/api.js` (`VITE_API_BASE_URL`).
- **API Layer (`backend/app/api/`)**: FastAPI routers (`health.py`, `system.py`, `documents.py`, `retrieval.py`, `chat.py`) handling request validation, dependency injection, and HTTP status mapping.
- **Service Layer (`backend/app/services/`)**:
  - `DocumentService`: Coordinates extraction, cleaning, chunking, embedding, Qdrant indexing, and rollback-safe cleanup.
  - `ChunkingService`: Token-aware chunker (`tiktoken` `cl100k_base`, `1000` target tokens, `120` overlap) preserving paragraphs, headings, and multi-section spans.
  - `GeminiEmbeddingService`: Google GenAI SDK (`gemini-embedding-001`, `3072` dimensions) with batching, dimension checks, and `429`/`5xx` exponential backoff.
  - `QdrantVectorStore`: Qdrant Cloud client enforcing HTTPS/API-key access (no local fallback), creating `COSINE` collections and `document_id` `KEYWORD` indexes.
  - `RetrievalService`: Orchestrates query embedding, Qdrant Top-K vector search (`with_vectors=True`), Maximal Marginal Relevance (`MMR`) diversification, and Cohere Rerank (`rerank-v3.5`).
  - `CohereRerankerService`: Cohere `ClientV2.rerank` wrapper preserving source metadata.
  - `ChatService` & `GroqLLMService`: Applies the `MIN_RELEVANCE_SCORE` no-answer guardrail, builds XML-delimited grounded prompts (`prompt_builder.py`), invokes Groq (`openai/gpt-oss-120b`), constructs deterministic citations strictly from retrieved chunk records, and reports usage and estimated cost.

## 2. Pipeline & Transaction Safety

### Ingestion Rollback Ordering
1. Extract & clean text (`pypdf` / `clean_text`).
2. Split into token-aware chunks (`ChunkingService`).
3. Generate `3072`-dimensional embeddings (`GeminiEmbeddingService.embed_chunks`).
4. Upsert points (`chunk_id` UUIDs + metadata payloads) into Qdrant Cloud (`QdrantVectorStore.upsert_chunks`).
5. Persist local chunk and document JSON files (`backend/data/`) **only after** Qdrant upsert succeeds. If local disk writes fail after upsert, `QdrantVectorStore.delete_by_document_id` rolls back Qdrant points and unlinks temporary upload files.

### Deletion Ordering
`DocumentService.delete_document` deletes matching points in Qdrant Cloud **first** (`FilterSelector` on indexed `document_id`) before removing local metadata, chunk JSON, and uploaded PDF files. If Qdrant deletion fails, local records are preserved so orphan vectors are never left behind silently.

### Security & Secret Handling
- All provider secrets live in `.env` (gitignored) and are read via `Settings` (`backend/app/core/config.py`).
- `GET /api/system/status` exposes only non-secret model names, numeric parameters, and boolean readiness flags (`configured: true/false`), explicitly omitting API keys and `QDRANT_URL`.
- Service error handlers scrub configured keys from exception messages before logging or returning HTTP error payloads.
- Retrieved document text is escaped and isolated inside `<document_text>` delimiters with explicit untrusted-data system instructions.


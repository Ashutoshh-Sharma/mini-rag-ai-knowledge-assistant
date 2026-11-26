import math
import time

from app.core.config import settings
from app.schemas.retrieval import (
    RerankedChunk,
    RetrievalSearchResponse,
    RetrievedChunk,
)
from app.services.embedding_service import (
    GeminiEmbeddingService,
    get_embedding_service,
)
from app.services.reranker_service import (
    CohereRerankerService,
    get_reranker_service,
)
from app.services.vector_store import QdrantVectorStore, get_vector_store
from app.utils.mmr import select_mmr_candidates


class RetrievalValidationError(ValueError):
    """Raised when retrieval request parameters are invalid."""


class RetrievalService:
    """Coordinates query embedding, Qdrant retrieval, MMR, and Cohere reranking."""

    def __init__(
        self,
        embedding_service: GeminiEmbeddingService | None = None,
        vector_store: QdrantVectorStore | None = None,
        reranker_service: CohereRerankerService | None = None,
        default_top_k: int | None = None,
        final_context_k: int | None = None,
        mmr_lambda: float | None = None,
    ) -> None:
        self._embedding_service = embedding_service or get_embedding_service()
        self._vector_store = vector_store or get_vector_store()
        self._reranker_service = reranker_service or get_reranker_service()
        self.default_top_k = (
            default_top_k
            if default_top_k is not None
            else settings.retrieval_top_k
        )
        self.final_context_k = (
            final_context_k
            if final_context_k is not None
            else settings.final_context_k
        )
        self.mmr_lambda = (
            mmr_lambda if mmr_lambda is not None else settings.mmr_lambda
        )

        if self.default_top_k <= 0:
            raise RetrievalValidationError("RETRIEVAL_TOP_K must be positive.")
        if self.final_context_k <= 0:
            raise RetrievalValidationError("FINAL_CONTEXT_K must be positive.")
        if not 0.0 <= self.mmr_lambda <= 1.0:
            raise RetrievalValidationError("MMR_LAMBDA must be between 0.0 and 1.0.")

    def search(
        self,
        question: str,
        top_k: int | None = None,
    ) -> RetrievalSearchResponse:
        """Execute full retrieval pipeline for a user question."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise RetrievalValidationError("Question is required and cannot be empty.")

        effective_top_k = top_k if top_k is not None else self.default_top_k
        if effective_top_k <= 0 or effective_top_k > 50:
            raise RetrievalValidationError("top_k must be between 1 and 50.")

        effective_final_k = min(self.final_context_k, effective_top_k)
        start_time = time.perf_counter()

        # 1. Embed query with RETRIEVAL_QUERY task type.
        query_vector = self._embedding_service.embed_query(cleaned_question)

        # 2. Retrieve Top-K candidates (with vectors for MMR).
        matches = self._vector_store.similarity_search(
            query_vector=query_vector,
            limit=effective_top_k,
            with_vectors=True,
        )

        if not matches:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return RetrievalSearchResponse(
                question=cleaned_question,
                top_k=effective_top_k,
                final_k=effective_final_k,
                mmr_lambda=self.mmr_lambda,
                retrieved_chunks=[],
                reranked_chunks=[],
                total_retrieved=0,
                total_reranked=0,
                duration_ms=duration_ms,
            )

        # 3. MMR diversification across retrieved candidates.
        mmr_pool_size = (
            len(matches)
            if len(matches) <= effective_final_k
            else max(effective_final_k, math.ceil(len(matches) * 0.7))
        )
        full_mmr_ranking = select_mmr_candidates(
            query_vector=query_vector,
            candidates=matches,
            lambda_mult=self.mmr_lambda,
            top_n=len(matches),
        )
        mmr_scores_by_id = {
            sel.match.chunk_id: sel.mmr_score for sel in full_mmr_ranking
        }
        selected_ids = {
            sel.match.chunk_id for sel in full_mmr_ranking[:mmr_pool_size]
        }

        retrieved_chunks = [
            RetrievedChunk(
                chunk_id=match.chunk_id,
                document_id=match.payload.document_id,
                document_title=match.payload.document_title,
                source=match.payload.source,
                section=match.payload.section,
                chunk_index=match.payload.chunk_index,
                token_count=match.payload.token_count,
                text=match.payload.text,
                similarity_score=match.score,
                mmr_score=mmr_scores_by_id.get(match.chunk_id),
                selected_by_mmr=match.chunk_id in selected_ids,
            )
            for match in matches
        ]

        mmr_candidates_for_rerank = [
            RetrievedChunk(
                chunk_id=sel.match.chunk_id,
                document_id=sel.match.payload.document_id,
                document_title=sel.match.payload.document_title,
                source=sel.match.payload.source,
                section=sel.match.payload.section,
                chunk_index=sel.match.payload.chunk_index,
                token_count=sel.match.payload.token_count,
                text=sel.match.payload.text,
                similarity_score=sel.match.score,
                mmr_score=sel.mmr_score,
                selected_by_mmr=True,
            )
            for sel in full_mmr_ranking[:mmr_pool_size]
        ]

        # 4. Cohere Rerank over diversified candidates -> final context selection.
        reranked_chunks: list[RerankedChunk] = self._reranker_service.rerank(
            query=cleaned_question,
            candidates=mmr_candidates_for_rerank,
            top_n=effective_final_k,
        )

        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        return RetrievalSearchResponse(
            question=cleaned_question,
            top_k=effective_top_k,
            final_k=effective_final_k,
            mmr_lambda=self.mmr_lambda,
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            total_retrieved=len(retrieved_chunks),
            total_reranked=len(reranked_chunks),
            duration_ms=duration_ms,
        )


def get_retrieval_service() -> RetrievalService:
    """FastAPI dependency returning the configured RetrievalService."""
    return RetrievalService()


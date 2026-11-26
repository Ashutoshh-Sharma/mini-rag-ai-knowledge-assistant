from datetime import datetime, timezone
from fastapi import APIRouter

from app.core.config import settings
from app.schemas.system import (
    ChunkingConfigStatus,
    EmbeddingConfigStatus,
    LLMConfigStatus,
    RetrievalConfigStatus,
    SystemStatusResponse,
    VectorStoreConfigStatus,
)

router = APIRouter(prefix="/system", tags=["system"])


@router.get(
    "/status",
    response_model=SystemStatusResponse,
    summary="Runtime system status and non-secret pipeline configuration",
)
def get_system_status() -> SystemStatusResponse:
    """Return active non-secret pipeline settings and provider readiness flags."""
    return SystemStatusResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        version=settings.app_version,
        timestamp=datetime.now(timezone.utc).isoformat(),
        chunking=ChunkingConfigStatus(
            tokenizer_encoding=settings.tokenizer_encoding,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
        ),
        embedding=EmbeddingConfigStatus(
            model=settings.gemini_embedding_model,
            dimensions=settings.gemini_embedding_dimensions,
            batch_size=settings.gemini_embedding_batch_size,
            configured=bool(settings.gemini_api_key),
        ),
        vector_store=VectorStoreConfigStatus(
            collection_name=settings.qdrant_collection_name,
            distance="COSINE",
            configured=bool(settings.qdrant_url and settings.qdrant_api_key),
        ),
        retrieval=RetrievalConfigStatus(
            rerank_model=settings.cohere_rerank_model,
            cohere_configured=bool(settings.cohere_api_key),
            top_k=settings.retrieval_top_k,
            final_k=settings.final_context_k,
            mmr_lambda=settings.mmr_lambda,
        ),
        llm=LLMConfigStatus(
            model=settings.groq_model,
            timeout_seconds=settings.groq_timeout_seconds,
            max_completion_tokens=settings.groq_max_completion_tokens,
            temperature=settings.groq_temperature,
            min_relevance_score=settings.min_relevance_score,
            configured=bool(settings.groq_api_key),
        ),
    )


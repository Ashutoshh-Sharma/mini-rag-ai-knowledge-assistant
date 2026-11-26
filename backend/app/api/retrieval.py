from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.retrieval import RetrievalSearchRequest, RetrievalSearchResponse
from app.services.embedding_service import (
    EmbeddingConfigurationError,
    EmbeddingRateLimitError,
    EmbeddingServiceError,
)
from app.services.reranker_service import (
    RerankerConfigurationError,
    RerankerError,
    RerankerRateLimitError,
)
from app.services.retrieval_service import (
    RetrievalService,
    RetrievalValidationError,
    get_retrieval_service,
)
from app.services.vector_store import (
    VectorStoreConfigurationError,
    VectorStoreError,
)

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post(
    "/search",
    response_model=RetrievalSearchResponse,
    summary="Retrieve and rerank relevant document chunks",
)
def search_chunks(
    payload: RetrievalSearchRequest,
    service: RetrievalService = Depends(get_retrieval_service),
) -> RetrievalSearchResponse:
    """Embed question, retrieve Top-K chunks, apply MMR, and rerank via Cohere."""
    try:
        return service.search(question=payload.question, top_k=payload.top_k)
    except RetrievalValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (
        EmbeddingRateLimitError,
        RerankerRateLimitError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (
        EmbeddingConfigurationError,
        VectorStoreConfigurationError,
        RerankerConfigurationError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (EmbeddingServiceError, VectorStoreError, RerankerError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


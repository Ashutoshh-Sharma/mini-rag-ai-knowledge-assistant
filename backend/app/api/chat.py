from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.chat import ChatQueryRequest, ChatQueryResponse
from app.services.chat_service import ChatService, get_chat_service
from app.services.embedding_service import (
    EmbeddingConfigurationError,
    EmbeddingRateLimitError,
    EmbeddingServiceError,
)
from app.services.llm_service import (
    LLMConfigurationError,
    LLMRateLimitError,
    LLMServiceError,
    LLMTimeoutError,
)
from app.services.reranker_service import (
    RerankerConfigurationError,
    RerankerError,
    RerankerRateLimitError,
)
from app.services.retrieval_service import RetrievalValidationError
from app.services.vector_store import (
    VectorStoreConfigurationError,
    VectorStoreError,
)

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post(
    "/query",
    response_model=ChatQueryResponse,
    summary="Generate a grounded answer with citations",
)
def query_rag(
    payload: ChatQueryRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatQueryResponse:
    """Run retrieval, MMR, Cohere reranking, and Groq grounded answer generation."""
    try:
        return service.query(question=payload.question, top_k=payload.top_k)
    except RetrievalValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except LLMTimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(exc),
        ) from exc
    except (
        EmbeddingRateLimitError,
        RerankerRateLimitError,
        LLMRateLimitError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except (
        EmbeddingConfigurationError,
        VectorStoreConfigurationError,
        RerankerConfigurationError,
        LLMConfigurationError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (
        EmbeddingServiceError,
        VectorStoreError,
        RerankerError,
        LLMServiceError,
    ) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


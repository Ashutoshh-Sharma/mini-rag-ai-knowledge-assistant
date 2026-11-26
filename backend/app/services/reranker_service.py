import math
from typing import Any

import cohere
from cohere.core.api_error import ApiError
from cohere.errors import (
    ForbiddenError,
    InvalidTokenError,
    TooManyRequestsError,
    UnauthorizedError,
)

from app.core.config import settings
from app.schemas.retrieval import RerankedChunk, RetrievedChunk


class RerankerError(Exception):
    """Base error for reranking failures."""


class RerankerConfigurationError(RerankerError):
    """Raised when Cohere credentials or model configuration are invalid."""


class RerankerRateLimitError(RerankerError):
    """Raised when Cohere API rate limit is exceeded."""


class CohereRerankerService:
    """Reranks candidate chunks against a query using Cohere ClientV2."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._api_key = (
            api_key if api_key is not None else settings.cohere_api_key
        ).strip()
        self.model = (model or settings.cohere_rerank_model).strip()
        self._client = client

        if not self.model:
            raise RerankerConfigurationError(
                "COHERE_RERANK_MODEL must be configured."
            )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise RerankerConfigurationError(
                "COHERE_API_KEY is missing. Configure a valid Cohere API key."
            )
        self._client = cohere.ClientV2(api_key=self._api_key)
        return self._client

    def _sanitize_error_message(self, message: str) -> str:
        if self._api_key and self._api_key in message:
            return message.replace(self._api_key, "[REDACTED]")
        return message

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_n: int,
    ) -> list[RerankedChunk]:
        """Rerank candidate chunks using Cohere Rerank and return top_n results."""
        if not candidates:
            return []

        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise RerankerError("Rerank query cannot be empty.")

        effective_top_n = min(max(top_n, 1), len(candidates))
        documents = [candidate.text for candidate in candidates]
        client = self._get_client()

        try:
            response = client.rerank(
                model=self.model,
                query=cleaned_query,
                documents=documents,
                top_n=effective_top_n,
            )
        except (UnauthorizedError, InvalidTokenError, ForbiddenError) as exc:
            raise RerankerConfigurationError(
                "Cohere API authentication failed. Verify COHERE_API_KEY."
            ) from exc
        except TooManyRequestsError as exc:
            raise RerankerRateLimitError(
                "Cohere Rerank API rate limit exceeded."
            ) from exc
        except ApiError as exc:
            status_code = getattr(exc, "status_code", None)
            if status_code in (401, 403):
                raise RerankerConfigurationError(
                    "Cohere API authentication failed. Verify COHERE_API_KEY."
                ) from exc
            if status_code == 429:
                raise RerankerRateLimitError(
                    "Cohere Rerank API rate limit exceeded."
                ) from exc
            raise RerankerError(
                f"Cohere Rerank API failed (status {status_code})."
            ) from exc
        except Exception as exc:
            raise RerankerError(
                f"Cohere reranking failed: {self._sanitize_error_message(str(exc))}"
            ) from exc

        results = list(getattr(response, "results", None) or [])
        reranked: list[RerankedChunk] = []

        for rank, result in enumerate(results, start=1):
            idx = getattr(result, "index", None)
            score = getattr(result, "relevance_score", None)
            if not isinstance(idx, int) or idx < 0 or idx >= len(candidates):
                raise RerankerError(
                    f"Cohere Rerank returned invalid candidate index: {idx}."
                )
            if not isinstance(score, (int, float)) or not math.isfinite(score):
                raise RerankerError(
                    "Cohere Rerank returned an invalid relevance score."
                )

            candidate = candidates[idx]
            reranked.append(
                RerankedChunk(
                    chunk_id=candidate.chunk_id,
                    document_id=candidate.document_id,
                    document_title=candidate.document_title,
                    source=candidate.source,
                    section=candidate.section,
                    chunk_index=candidate.chunk_index,
                    token_count=candidate.token_count,
                    text=candidate.text,
                    similarity_score=candidate.similarity_score,
                    mmr_score=candidate.mmr_score,
                    relevance_score=float(score),
                    rerank_rank=rank,
                )
            )

        return reranked


def get_reranker_service() -> CohereRerankerService:
    """Return the configured CohereRerankerService instance."""
    return CohereRerankerService()


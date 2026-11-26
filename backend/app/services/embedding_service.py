import logging
import math
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from app.core.config import settings
from app.schemas.chunk import DocumentChunk

logger = logging.getLogger(__name__)


class EmbeddingServiceError(Exception):
    """Base error for embedding generation failures."""


class EmbeddingConfigurationError(EmbeddingServiceError):
    """Raised when Gemini embedding credentials or settings are invalid."""


class EmbeddingValidationError(EmbeddingServiceError):
    """Raised when input text is empty or invalid for embedding."""


class EmbeddingDimensionError(EmbeddingServiceError):
    """Raised when returned vector dimensions do not match configuration."""


class EmbeddingRateLimitError(EmbeddingServiceError):
    """Raised when Gemini API rate limits persist after retries."""


class GeminiEmbeddingService:
    """Generates and validates vector embeddings using the Google GenAI SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        expected_dimensions: int | None = None,
        batch_size: int | None = None,
        max_retries: int = 3,
        base_delay_seconds: float = 1.0,
        client: Any | None = None,
    ) -> None:
        self._api_key = (
            api_key if api_key is not None else settings.gemini_api_key
        ).strip()
        self.model = (model or settings.gemini_embedding_model).strip()
        self.expected_dimensions = (
            expected_dimensions
            if expected_dimensions is not None
            else settings.gemini_embedding_dimensions
        )
        self.batch_size = (
            batch_size
            if batch_size is not None
            else settings.gemini_embedding_batch_size
        )
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self._client = client

        if not self.model:
            raise EmbeddingConfigurationError(
                "GEMINI_EMBEDDING_MODEL must be configured."
            )
        if self.expected_dimensions <= 0:
            raise EmbeddingConfigurationError(
                "GEMINI_EMBEDDING_DIMENSIONS must be a positive integer."
            )
        if self.batch_size <= 0:
            raise EmbeddingConfigurationError(
                "GEMINI_EMBEDDING_BATCH_SIZE must be a positive integer."
            )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY is missing. Configure a valid Gemini API key."
            )
        self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _sanitize_error_message(self, message: str) -> str:
        if self._api_key and self._api_key in message:
            return message.replace(self._api_key, "[REDACTED]")
        return message

    def _validate_vectors(
        self, raw_embeddings: list[Any], expected_count: int
    ) -> list[list[float]]:
        if len(raw_embeddings) != expected_count:
            raise EmbeddingServiceError(
                f"Expected {expected_count} embeddings from Gemini API, got {len(raw_embeddings)}."
            )

        vectors: list[list[float]] = []
        for idx, item in enumerate(raw_embeddings):
            values = list(getattr(item, "values", None) or [])
            if len(values) != self.expected_dimensions:
                raise EmbeddingDimensionError(
                    f"Embedding dimension mismatch at index {idx}: "
                    f"expected {self.expected_dimensions}, got {len(values)}."
                )
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                raise EmbeddingServiceError(
                    f"Embedding at index {idx} contains non-finite values."
                )
            vectors.append([float(v) for v in values])
        return vectors

    def _embed_batch(
        self,
        batch: list[str],
        task_type: str,
        title: str | None = None,
    ) -> list[list[float]]:
        client = self._get_client()
        config_kwargs: dict[str, Any] = {
            "task_type": task_type,
            "output_dimensionality": self.expected_dimensions,
        }
        if task_type == "RETRIEVAL_DOCUMENT" and title:
            config_kwargs["title"] = title[:255]
        config = types.EmbedContentConfig(**config_kwargs)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self.model,
                    contents=batch,
                    config=config,
                )
                embeddings = getattr(response, "embeddings", None) or []
                return self._validate_vectors(list(embeddings), len(batch))
            except EmbeddingServiceError:
                raise
            except genai_errors.APIError as exc:
                last_exc = exc
                status_code = getattr(exc, "code", None)
                if status_code in (400, 401, 403, 404):
                    raise EmbeddingConfigurationError(
                        f"Gemini API authentication or request failed (status {status_code})."
                    ) from exc

                is_retryable = status_code in (429, 500, 502, 503, 504)
                if not is_retryable or attempt >= self.max_retries:
                    if status_code == 429:
                        raise EmbeddingRateLimitError(
                            "Gemini embedding rate limit exceeded after retries."
                        ) from exc
                    raise EmbeddingServiceError(
                        f"Gemini embedding request failed (status {status_code})."
                    ) from exc

                delay = self.base_delay_seconds * (2**attempt)
                logger.warning(
                    "Gemini embedding call hit retryable status %s; retrying in %.1fs (attempt %d/%d).",
                    status_code,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
            except Exception as exc:
                safe_msg = self._sanitize_error_message(str(exc))
                raise EmbeddingServiceError(
                    f"Unexpected Gemini embedding failure: {safe_msg}"
                ) from exc

        raise EmbeddingServiceError(
            f"Gemini embedding request failed: {self._sanitize_error_message(str(last_exc))}"
        )

    def embed_texts(
        self,
        texts: list[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
        title: str | None = None,
    ) -> list[list[float]]:
        """Generate embeddings for a list of non-empty texts using batching."""
        if not texts:
            return []

        cleaned_texts: list[str] = []
        for idx, text in enumerate(texts):
            stripped = (text or "").strip()
            if not stripped:
                raise EmbeddingValidationError(
                    f"Cannot embed empty text at index {idx}."
                )
            cleaned_texts.append(stripped)

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned_texts), self.batch_size):
            batch = cleaned_texts[start : start + self.batch_size]
            all_vectors.extend(
                self._embed_batch(batch, task_type=task_type, title=title)
            )
        return all_vectors

    def embed_chunks(self, chunks: list[DocumentChunk]) -> list[list[float]]:
        """Generate retrieval-document embeddings for a list of document chunks."""
        if not chunks:
            return []
        document_title = chunks[0].document_title
        return self.embed_texts(
            [chunk.text for chunk in chunks],
            task_type="RETRIEVAL_DOCUMENT",
            title=document_title,
        )

    def embed_query(self, query: str) -> list[float]:
        """Generate a retrieval-query embedding for similarity search."""
        stripped = (query or "").strip()
        if not stripped:
            raise EmbeddingValidationError("Search query cannot be empty.")
        vectors = self.embed_texts([stripped], task_type="RETRIEVAL_QUERY")
        return vectors[0]


def get_embedding_service() -> GeminiEmbeddingService:
    """Return the configured GeminiEmbeddingService instance."""
    return GeminiEmbeddingService()


import logging
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import settings
from app.schemas.chunk import DocumentChunk
from app.schemas.vector import VectorChunkPayload, VectorSearchMatch

logger = logging.getLogger(__name__)


class VectorStoreError(Exception):
    """Base error for Qdrant vector store operations."""


class VectorStoreConfigurationError(VectorStoreError):
    """Raised when Qdrant Cloud URL, API key, or collection schema is invalid."""


class VectorStoreConnectionError(VectorStoreError):
    """Raised when Qdrant Cloud cannot be reached or rejects requests."""


class QdrantVectorStore:
    """Manages Qdrant Cloud collections, chunk upserts, search, and deletion."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str | None = None,
        vector_size: int | None = None,
        distance: models.Distance = models.Distance.COSINE,
        client: Any | None = None,
    ) -> None:
        self._url = (url if url is not None else settings.qdrant_url).strip()
        self._api_key = (
            api_key if api_key is not None else settings.qdrant_api_key
        ).strip()
        self.collection_name = (
            collection_name or settings.qdrant_collection_name
        ).strip()
        self.vector_size = (
            vector_size
            if vector_size is not None
            else settings.gemini_embedding_dimensions
        )
        self.distance = distance
        self._client = client

        if not self.collection_name:
            raise VectorStoreConfigurationError(
                "QDRANT_COLLECTION_NAME must be configured."
            )
        if self.vector_size <= 0:
            raise VectorStoreConfigurationError(
                "Vector dimension size must be a positive integer."
            )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._url:
            raise VectorStoreConfigurationError(
                "QDRANT_URL is missing. Configure your Qdrant Cloud endpoint URL."
            )
        if not (
            self._url.startswith("https://") or self._url.startswith("http://")
        ):
            raise VectorStoreConfigurationError(
                "QDRANT_URL must be a valid HTTP(S) Qdrant endpoint URL; local file/memory fallback is disabled."
            )
        if not self._api_key:
            raise VectorStoreConfigurationError(
                "QDRANT_API_KEY is missing. Configure your Qdrant Cloud API key."
            )
        self._client = QdrantClient(
            url=self._url,
            api_key=self._api_key,
            timeout=30.0,
        )
        return self._client

    def _sanitize_error_message(self, message: str) -> str:
        sanitized = message
        if self._api_key and self._api_key in sanitized:
            sanitized = sanitized.replace(self._api_key, "[REDACTED]")
        return sanitized

    def verify_connection(self) -> None:
        """Verify connectivity and authentication with Qdrant Cloud."""
        client = self._get_client()
        try:
            client.get_collections()
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to connect to Qdrant Cloud: {self._sanitize_error_message(str(exc))}"
            ) from exc

    def ensure_collection(self) -> None:
        """Create the Qdrant collection and document_id payload index if missing."""
        client = self._get_client()
        try:
            exists = client.collection_exists(self.collection_name)
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Unable to check Qdrant collection: {self._sanitize_error_message(str(exc))}"
            ) from exc

        if not exists:
            try:
                client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=self.vector_size,
                        distance=self.distance,
                    ),
                )
                client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception as exc:
                raise VectorStoreConnectionError(
                    f"Unable to create Qdrant collection: {self._sanitize_error_message(str(exc))}"
                ) from exc
            return

        # Validate existing collection vector dimensions.
        try:
            info = client.get_collection(self.collection_name)
            vectors_cfg = getattr(
                getattr(getattr(info, "config", None), "params", None),
                "vectors",
                None,
            )
            existing_size = getattr(vectors_cfg, "size", None)
            if existing_size is not None and existing_size != self.vector_size:
                raise VectorStoreConfigurationError(
                    f"Qdrant collection '{self.collection_name}' has vector size "
                    f"{existing_size}, expected {self.vector_size}."
                )
            payload_schema = getattr(info, "payload_schema", None) or {}
            if "document_id" not in payload_schema:
                client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name="document_id",
                    field_schema=models.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Unable to inspect Qdrant collection: {self._sanitize_error_message(str(exc))}"
            ) from exc

    def upsert_chunks(
        self, chunks: list[DocumentChunk], embeddings: list[list[float]]
    ) -> int:
        """Upsert document chunk vectors and metadata payloads into Qdrant."""
        if len(chunks) != len(embeddings):
            raise VectorStoreConfigurationError(
                f"Chunk count ({len(chunks)}) does not match embedding count ({len(embeddings)})."
            )
        if not chunks:
            return 0

        for idx, vector in enumerate(embeddings):
            if len(vector) != self.vector_size:
                raise VectorStoreConfigurationError(
                    f"Vector at index {idx} has dimension {len(vector)}, "
                    f"expected {self.vector_size}."
                )

        self.ensure_collection()
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector=vector,
                payload=VectorChunkPayload(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    source=chunk.source,
                    section=chunk.section,
                    chunk_index=chunk.chunk_index,
                    token_count=chunk.token_count,
                    text=chunk.text,
                ).model_dump(),
            )
            for chunk, vector in zip(chunks, embeddings)
        ]

        client = self._get_client()
        try:
            client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to upsert vectors into Qdrant Cloud: {self._sanitize_error_message(str(exc))}"
            ) from exc

        return len(points)

    def similarity_search(
        self,
        query_vector: list[float],
        limit: int = 5,
        document_id: str | None = None,
        with_vectors: bool = False,
    ) -> list[VectorSearchMatch]:
        """Search Qdrant Cloud for the closest chunk vectors to query_vector."""
        if len(query_vector) != self.vector_size:
            raise VectorStoreConfigurationError(
                f"Query vector dimension {len(query_vector)} does not match "
                f"expected {self.vector_size}."
            )
        if limit <= 0:
            raise VectorStoreConfigurationError("Search limit must be positive.")

        query_filter = None
        if document_id:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            )

        client = self._get_client()
        try:
            response = client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                query_filter=query_filter,
                limit=limit,
                with_payload=True,
                with_vectors=with_vectors,
            )
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Qdrant similarity search failed: {self._sanitize_error_message(str(exc))}"
            ) from exc

        matches: list[VectorSearchMatch] = []
        for point in getattr(response, "points", []) or []:
            payload_dict = dict(getattr(point, "payload", None) or {})
            raw_vector = getattr(point, "vector", None) if with_vectors else None
            vector_list = (
                [float(v) for v in raw_vector]
                if isinstance(raw_vector, (list, tuple))
                else None
            )
            matches.append(
                VectorSearchMatch(
                    chunk_id=str(getattr(point, "id", payload_dict.get("chunk_id", ""))),
                    score=float(getattr(point, "score", 0.0)),
                    payload=VectorChunkPayload(**payload_dict),
                    vector=vector_list,
                )
            )
        return matches

    def delete_by_document_id(self, document_id: str) -> None:
        """Delete all vector points associated with a document_id."""
        client = self._get_client()
        try:
            if not client.collection_exists(self.collection_name):
                return
            client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="document_id",
                                match=models.MatchValue(value=document_id),
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreConnectionError(
                f"Failed to delete document vectors from Qdrant Cloud: {self._sanitize_error_message(str(exc))}"
            ) from exc


def get_vector_store() -> QdrantVectorStore:
    """Return the configured QdrantVectorStore instance."""
    return QdrantVectorStore()

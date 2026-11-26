import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors
from qdrant_client import models

from app.schemas.chunk import DocumentChunk
from app.services.document_service import DocumentService
from app.services.embedding_service import (
    EmbeddingConfigurationError,
    EmbeddingDimensionError,
    EmbeddingRateLimitError,
    EmbeddingValidationError,
    GeminiEmbeddingService,
)
from app.services.vector_store import (
    QdrantVectorStore,
    VectorStoreConfigurationError,
    VectorStoreConnectionError,
)


def _make_chunk(
    chunk_id: str = "11111111-1111-1111-1111-111111111111",
    document_id: str = "22222222-2222-2222-2222-222222222222",
    chunk_index: int = 0,
    text: str = "Mini RAG uses Gemini embeddings and Qdrant Cloud.",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id=document_id,
        document_title="Architecture Spec",
        source="spec.pdf",
        section="Vector Storage",
        chunk_index=chunk_index,
        start_position=0,
        end_position=len(text),
        token_count=10,
        text=text,
    )


class EmbeddingAndVectorStoreTests(unittest.TestCase):
    def test_1_and_2_embedding_generation_batching_and_dimension_validation(self) -> None:
        mock_client = MagicMock()
        mock_client.models.embed_content.side_effect = [
            SimpleNamespace(
                embeddings=[
                    SimpleNamespace(values=[0.1] * 3072),
                    SimpleNamespace(values=[0.2] * 3072),
                ]
            ),
            SimpleNamespace(
                embeddings=[SimpleNamespace(values=[0.3] * 3072)]
            ),
        ]

        service = GeminiEmbeddingService(
            api_key="test-key",
            model="gemini-embedding-001",
            expected_dimensions=3072,
            batch_size=2,
            client=mock_client,
        )
        chunks = [
            _make_chunk("00000000-0000-0000-0000-000000000001", chunk_index=0, text="Chunk A"),
            _make_chunk("00000000-0000-0000-0000-000000000002", chunk_index=1, text="Chunk B"),
            _make_chunk("00000000-0000-0000-0000-000000000003", chunk_index=2, text="Chunk C"),
        ]
        vectors = service.embed_chunks(chunks)

        self.assertEqual(len(vectors), 3)
        self.assertTrue(all(len(v) == 3072 for v in vectors))
        self.assertEqual(mock_client.models.embed_content.call_count, 2)

        first_call = mock_client.models.embed_content.call_args_list[0]
        self.assertEqual(first_call.kwargs["model"], "gemini-embedding-001")
        self.assertEqual(first_call.kwargs["contents"], ["Chunk A", "Chunk B"])
        self.assertEqual(first_call.kwargs["config"].task_type, "RETRIEVAL_DOCUMENT")
        self.assertEqual(first_call.kwargs["config"].output_dimensionality, 3072)

        # Dimension mismatch must fail loudly.
        bad_client = MagicMock()
        bad_client.models.embed_content.return_value = SimpleNamespace(
            embeddings=[SimpleNamespace(values=[0.1] * 768)]
        )
        strict_service = GeminiEmbeddingService(
            api_key="test-key",
            model="gemini-embedding-001",
            expected_dimensions=3072,
            client=bad_client,
        )
        with self.assertRaises(EmbeddingDimensionError):
            strict_service.embed_texts(["Hello"])

        with self.assertRaises(EmbeddingValidationError):
            service.embed_texts(["   "])

    def test_embedding_rate_limit_retries_and_auth_error_masking(self) -> None:
        rate_err = genai_errors.APIError(
            code=429, response_json={"error": {"message": "Rate limit"}}
        )
        ok_response = SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5] * 8)])

        retry_client = MagicMock()
        retry_client.models.embed_content.side_effect = [rate_err, ok_response]
        service = GeminiEmbeddingService(
            api_key="secret-gemini-key",
            expected_dimensions=8,
            max_retries=2,
            base_delay_seconds=0.0,
            client=retry_client,
        )
        with patch("app.services.embedding_service.time.sleep"):
            result = service.embed_query("What is Mini RAG?")
        self.assertEqual(len(result), 8)
        self.assertEqual(retry_client.models.embed_content.call_count, 2)
        query_call = retry_client.models.embed_content.call_args_list[1]
        self.assertEqual(query_call.kwargs["config"].task_type, "RETRIEVAL_QUERY")

        # Exhausted rate limit raises EmbeddingRateLimitError.
        always_429 = MagicMock()
        always_429.models.embed_content.side_effect = rate_err
        limited_service = GeminiEmbeddingService(
            api_key="secret-gemini-key",
            expected_dimensions=8,
            max_retries=1,
            base_delay_seconds=0.0,
            client=always_429,
        )
        with patch("app.services.embedding_service.time.sleep"):
            with self.assertRaises(EmbeddingRateLimitError):
                limited_service.embed_texts(["test"])

        # Auth error fails immediately without leaking API key.
        auth_err = genai_errors.APIError(
            code=401, response_json={"error": {"message": "Invalid key secret-gemini-key"}}
        )
        auth_client = MagicMock()
        auth_client.models.embed_content.side_effect = auth_err
        bad_auth_service = GeminiEmbeddingService(
            api_key="secret-gemini-key",
            expected_dimensions=8,
            client=auth_client,
        )
        with self.assertRaises(EmbeddingConfigurationError) as ctx:
            bad_auth_service.embed_texts(["test"])
        self.assertNotIn("secret-gemini-key", str(ctx.exception))

    def test_3_4_5_6_7_qdrant_collection_upsert_search_and_delete(self) -> None:
        mock_qdrant = MagicMock()
        mock_qdrant.collection_exists.return_value = False
        chunk = _make_chunk()
        mock_qdrant.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    id=chunk.chunk_id,
                    score=0.94,
                    payload={
                        "chunk_id": chunk.chunk_id,
                        "document_id": chunk.document_id,
                        "document_title": chunk.document_title,
                        "source": chunk.source,
                        "section": chunk.section,
                        "chunk_index": chunk.chunk_index,
                        "token_count": chunk.token_count,
                        "text": chunk.text,
                    },
                )
            ]
        )

        store = QdrantVectorStore(
            url="https://example-cluster.qdrant.io",
            api_key="secret-qdrant-key",
            collection_name="mini_rag_chunks",
            vector_size=3072,
            client=mock_qdrant,
        )

        # 3. Connection check
        store.verify_connection()
        mock_qdrant.get_collections.assert_called_once()

        # 4 & 5. Collection creation + upsert
        count = store.upsert_chunks([chunk], [[0.25] * 3072])
        self.assertEqual(count, 1)
        mock_qdrant.create_collection.assert_called_once()
        create_kwargs = mock_qdrant.create_collection.call_args.kwargs
        self.assertEqual(create_kwargs["collection_name"], "mini_rag_chunks")
        self.assertEqual(create_kwargs["vectors_config"].size, 3072)
        self.assertEqual(create_kwargs["vectors_config"].distance, models.Distance.COSINE)
        mock_qdrant.create_payload_index.assert_called_once()
        mock_qdrant.upsert.assert_called_once()
        upserted_point = mock_qdrant.upsert.call_args.kwargs["points"][0]
        self.assertEqual(upserted_point.id, chunk.chunk_id)
        self.assertEqual(
            set(upserted_point.payload.keys()),
            {
                "chunk_id",
                "document_id",
                "document_title",
                "source",
                "section",
                "chunk_index",
                "token_count",
                "text",
            },
        )

        # 6. Similarity search
        matches = store.similarity_search([0.25] * 3072, limit=3)
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].chunk_id, chunk.chunk_id)
        self.assertAlmostEqual(matches[0].score, 0.94)
        self.assertEqual(matches[0].payload.document_id, chunk.document_id)

        # 7. Document deletion
        mock_qdrant.collection_exists.return_value = True
        store.delete_by_document_id(chunk.document_id)
        mock_qdrant.delete.assert_called_once()

    def test_8_missing_or_invalid_credentials_and_no_local_fallback(self) -> None:
        missing_gemini = GeminiEmbeddingService(api_key="", expected_dimensions=3072)
        with self.assertRaises(EmbeddingConfigurationError):
            missing_gemini.embed_texts(["Hello"])

        missing_qdrant_url = QdrantVectorStore(url="", api_key="key", vector_size=3072)
        with self.assertRaises(VectorStoreConfigurationError):
            missing_qdrant_url.verify_connection()

        local_memory_qdrant = QdrantVectorStore(
            url=":memory:", api_key="key", vector_size=3072
        )
        with self.assertRaises(VectorStoreConfigurationError):
            local_memory_qdrant.verify_connection()

        missing_qdrant_key = QdrantVectorStore(
            url="https://example.qdrant.io", api_key="", vector_size=3072
        )
        with self.assertRaises(VectorStoreConfigurationError):
            missing_qdrant_key.verify_connection()

        # Verify secret scrubbing when Qdrant client raises an exception containing the key.
        failing_client = MagicMock()
        failing_client.get_collections.side_effect = RuntimeError(
            "401 Unauthorized for key super-secret-qdrant-token"
        )
        failing_store = QdrantVectorStore(
            url="https://example.qdrant.io",
            api_key="super-secret-qdrant-token",
            vector_size=3072,
            client=failing_client,
        )
        with self.assertRaises(VectorStoreConnectionError) as ctx:
            failing_store.verify_connection()
        self.assertNotIn("super-secret-qdrant-token", str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_partial_ingestion_failure_leaves_no_local_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub_embed = MagicMock()
            stub_embed.embed_chunks.return_value = [[0.1] * 8]
            failing_qdrant = MagicMock()
            failing_qdrant.upsert_chunks.side_effect = VectorStoreConnectionError(
                "Qdrant Cloud unavailable"
            )

            service = DocumentService(
                data_dir=Path(tmp),
                embedding_service=stub_embed,
                vector_store=failing_qdrant,
            )
            with self.assertRaises(VectorStoreConnectionError):
                service.ingest_text("Test Doc", "Some valid text content.")

            # Ensure nothing was committed locally after Qdrant failed.
            self.assertEqual(service.list_documents(), [])
            self.assertEqual(list((Path(tmp) / "chunks").glob("*.json")) if (Path(tmp) / "chunks").exists() else [], [])


if __name__ == "__main__":
    unittest.main()


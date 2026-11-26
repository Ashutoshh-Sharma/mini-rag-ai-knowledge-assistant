import json
import unittest
from unittest.mock import patch

from app.api.system import get_system_status
from app.core.config import Settings, _parse_cors_origins
from app.main import app


class SystemStatusTests(unittest.TestCase):
    def test_parse_cors_origins_strips_whitespace_and_trailing_slashes(self) -> None:
        parsed = _parse_cors_origins(
            " https://mini-rag.vercel.app/ , http://localhost:5173/// , "
        )
        self.assertEqual(
            parsed,
            ["https://mini-rag.vercel.app", "http://localhost:5173"],
        )

    def test_system_status_route_registered(self) -> None:
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/system/status", paths)

    def test_system_status_exposes_runtime_config_without_secrets(self) -> None:
        fake_settings = Settings(
            app_name="Mini RAG Test",
            app_env="development",
            app_version="0.1.0",
            tokenizer_encoding="cl100k_base",
            chunk_size_tokens=1000,
            chunk_overlap_tokens=120,
            gemini_api_key="AIza-secret-gemini-value",
            gemini_embedding_model="gemini-embedding-001",
            gemini_embedding_dimensions=3072,
            gemini_embedding_batch_size=50,
            qdrant_url="https://secret-cluster.qdrant.io:6333",
            qdrant_api_key="qdrant-secret-token",
            qdrant_collection_name="mini_rag_chunks",
            cohere_api_key="cohere-secret-token",
            cohere_rerank_model="rerank-v3.5",
            retrieval_top_k=10,
            final_context_k=5,
            mmr_lambda=0.7,
            groq_api_key="",
            groq_model="openai/gpt-oss-120b",
        )
        with patch("app.api.system.settings", fake_settings):
            res = get_system_status()

        self.assertEqual(res.status, "ok")
        self.assertEqual(res.chunking.tokenizer_encoding, "cl100k_base")
        self.assertEqual(res.embedding.model, "gemini-embedding-001")
        self.assertEqual(res.embedding.dimensions, 3072)
        self.assertTrue(res.embedding.configured)
        self.assertEqual(res.vector_store.collection_name, "mini_rag_chunks")
        self.assertEqual(res.vector_store.distance, "COSINE")
        self.assertTrue(res.vector_store.configured)
        self.assertEqual(res.retrieval.rerank_model, "rerank-v3.5")
        self.assertTrue(res.retrieval.cohere_configured)
        self.assertEqual(res.llm.model, "openai/gpt-oss-120b")
        self.assertFalse(res.llm.configured)

        serialized = json.dumps(res.model_dump())
        self.assertNotIn("AIza-secret-gemini-value", serialized)
        self.assertNotIn("secret-cluster.qdrant.io", serialized)
        self.assertNotIn("qdrant-secret-token", serialized)
        self.assertNotIn("cohere-secret-token", serialized)


if __name__ == "__main__":
    unittest.main()


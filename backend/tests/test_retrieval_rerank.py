import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from cohere.errors import TooManyRequestsError, UnauthorizedError
from fastapi import HTTPException

from app.api.retrieval import search_chunks
from app.main import app
from app.schemas.retrieval import RetrievalSearchRequest
from app.schemas.vector import VectorChunkPayload, VectorSearchMatch
from app.services.embedding_service import (
    EmbeddingConfigurationError,
    GeminiEmbeddingService,
)
from app.services.reranker_service import (
    CohereRerankerService,
    RerankerConfigurationError,
    RerankerError,
    RerankerRateLimitError,
)
from app.services.retrieval_service import RetrievalService, RetrievalValidationError
from app.services.vector_store import QdrantVectorStore, VectorStoreConnectionError
from app.utils.mmr import select_mmr_candidates


def _make_match(
    chunk_id: str,
    score: float,
    text: str,
    vector: list[float],
    section: str = "Overview",
    chunk_index: int = 0,
) -> VectorSearchMatch:
    return VectorSearchMatch(
        chunk_id=chunk_id,
        score=score,
        vector=vector,
        payload=VectorChunkPayload(
            chunk_id=chunk_id,
            document_id="22222222-2222-2222-2222-222222222222",
            document_title="Mini RAG Guide",
            source="guide.pdf",
            section=section,
            chunk_index=chunk_index,
            token_count=20,
            text=text,
        ),
    )


class RetrievalAndRerankTests(unittest.TestCase):
    def test_route_registered(self) -> None:
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/retrieval/search", paths)

    def test_empty_query_rejected(self) -> None:
        with self.assertRaises(ValueError):
            RetrievalSearchRequest(question="   ")

        service = RetrievalService(
            embedding_service=MagicMock(),
            vector_store=MagicMock(),
            reranker_service=MagicMock(),
        )
        with self.assertRaises(RetrievalValidationError):
            service.search("   ")

    def test_no_matching_documents_skips_reranker(self) -> None:
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [1.0, 0.0, 0.0]
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = []
        mock_reranker = MagicMock()

        service = RetrievalService(
            embedding_service=mock_embed,
            vector_store=mock_store,
            reranker_service=mock_reranker,
            default_top_k=10,
            final_context_k=5,
            mmr_lambda=0.7,
        )
        res = service.search("What is quantum entanglement?")
        self.assertEqual(res.total_retrieved, 0)
        self.assertEqual(res.total_reranked, 0)
        self.assertEqual(res.retrieved_chunks, [])
        self.assertEqual(res.reranked_chunks, [])
        self.assertGreaterEqual(res.duration_ms, 0.0)
        mock_reranker.rerank.assert_not_called()

    def test_mmr_diversification_reduces_redundant_duplicates(self) -> None:
        query_vec = [1.0, 0.0, 0.0]
        # c1 and c2 are near-identical vectors; c3 is slightly less similar to query
        # but orthogonal to c1/c2 so it adds diverse context.
        c1 = _make_match("c1", 0.99, "Primary chunk about chunking.", [0.99, 0.14, 0.0], chunk_index=0)
        c2 = _make_match("c2", 0.985, "Near duplicate chunk about chunking.", [0.985, 0.17, 0.0], chunk_index=1)
        c3 = _make_match("c3", 0.80, "Distinct chunk about Qdrant indexing.", [0.80, 0.0, 0.60], section="Indexing", chunk_index=2)

        diverse = select_mmr_candidates(
            query_vector=query_vec,
            candidates=[c1, c2, c3],
            lambda_mult=0.5,
            top_n=2,
        )
        self.assertEqual([item.match.chunk_id for item in diverse], ["c1", "c3"])

        pure_relevance = select_mmr_candidates(
            query_vector=query_vec,
            candidates=[c1, c2, c3],
            lambda_mult=1.0,
            top_n=2,
        )
        self.assertEqual([item.match.chunk_id for item in pure_relevance], ["c1", "c2"])

    def test_relevant_query_full_pipeline_and_rerank_order(self) -> None:
        query_vec = [1.0, 0.0, 0.0]
        mock_embed = MagicMock(spec=GeminiEmbeddingService)
        mock_embed.embed_query.return_value = query_vec

        c1 = _make_match("c1", 0.95, "Chunk one (redundant A)", [0.95, 0.31, 0.0], section="Intro", chunk_index=0)
        c2 = _make_match("c2", 0.94, "Chunk two (redundant A copy)", [0.94, 0.34, 0.0], section="Intro", chunk_index=1)
        c3 = _make_match("c3", 0.88, "Chunk three (MMR & Rerank best answer)", [0.88, 0.0, 0.47], section="Rerank", chunk_index=2)
        c4 = _make_match("c4", 0.82, "Chunk four (secondary detail)", [0.82, -0.57, 0.0], section="Details", chunk_index=3)

        mock_store = MagicMock(spec=QdrantVectorStore)
        mock_store.similarity_search.return_value = [c1, c2, c3, c4]

        # MMR selects [c1, c4, c3] (dropping redundant c2); mock Cohere promotes c3 (index=2) to rank 1.
        mock_cohere = MagicMock()
        mock_cohere.rerank.return_value = SimpleNamespace(
            results=[
                SimpleNamespace(index=2, relevance_score=0.97),
                SimpleNamespace(index=0, relevance_score=0.61),
            ]
        )
        reranker = CohereRerankerService(
            api_key="cohere-test-key",
            model="rerank-v3.5",
            client=mock_cohere,
        )

        service = RetrievalService(
            embedding_service=mock_embed,
            vector_store=mock_store,
            reranker_service=reranker,
            default_top_k=10,
            final_context_k=2,
            mmr_lambda=0.6,
        )
        response = search_chunks(
            payload=RetrievalSearchRequest(question="How does reranking work?"),
            service=service,
        )

        mock_store.similarity_search.assert_called_once_with(
            query_vector=query_vec,
            limit=10,
            with_vectors=True,
        )
        self.assertEqual(response.total_retrieved, 4)
        self.assertEqual(response.total_reranked, 2)
        self.assertGreaterEqual(response.duration_ms, 0.0)
        self.assertEqual(response.reranked_chunks[0].chunk_id, "c3")
        self.assertEqual(response.reranked_chunks[0].rerank_rank, 1)
        self.assertAlmostEqual(response.reranked_chunks[0].relevance_score, 0.97)
        self.assertEqual(response.reranked_chunks[0].section, "Rerank")
        self.assertEqual(response.reranked_chunks[0].source, "guide.pdf")
        self.assertEqual(response.reranked_chunks[1].rerank_rank, 2)
        # Ensure redundant duplicate c2 was filtered out by MMR (pool size 3 of 4).
        mmr_selected_ids = {c.chunk_id for c in response.retrieved_chunks if c.selected_by_mmr}
        self.assertNotIn("c2", mmr_selected_ids)

    def test_irrelevant_query_preserves_low_scores_truthfully(self) -> None:
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [0.1, 0.9, 0.0]
        c1 = _make_match("c1", 0.12, "Unrelated chunk text.", [0.9, 0.1, 0.0])
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [c1]

        mock_cohere = MagicMock()
        mock_cohere.rerank.return_value = SimpleNamespace(
            results=[SimpleNamespace(index=0, relevance_score=0.03)]
        )
        reranker = CohereRerankerService(api_key="test", client=mock_cohere)

        service = RetrievalService(
            embedding_service=mock_embed,
            vector_store=mock_store,
            reranker_service=reranker,
        )
        res = service.search("Recipe for sourdough bread?")
        self.assertEqual(res.total_reranked, 1)
        self.assertAlmostEqual(res.reranked_chunks[0].similarity_score, 0.12)
        self.assertAlmostEqual(res.reranked_chunks[0].relevance_score, 0.03)

    def test_missing_credentials_and_provider_failures(self) -> None:
        # Missing Cohere API key
        missing_cohere = CohereRerankerService(api_key="")
        with self.assertRaises(RerankerConfigurationError):
            missing_cohere.rerank(
                "query",
                [
                    SimpleNamespace(
                        chunk_id="c1",
                        document_id="d1",
                        document_title="t",
                        source="s",
                        section="sec",
                        chunk_index=0,
                        token_count=5,
                        text="hello",
                        similarity_score=0.5,
                        mmr_score=0.5,
                    )
                ],
                top_n=1,
            )

        # Cohere unauthorized error
        unauth_client = MagicMock()
        unauth_client.rerank.side_effect = UnauthorizedError(body={"message": "Bad key"})
        unauth_reranker = CohereRerankerService(api_key="secret-cohere", client=unauth_client)
        with self.assertRaises(RerankerConfigurationError) as ctx:
            unauth_reranker.rerank(
                "query",
                [
                    SimpleNamespace(
                        chunk_id="c1",
                        document_id="d1",
                        document_title="t",
                        source="s",
                        section="sec",
                        chunk_index=0,
                        token_count=5,
                        text="hello",
                        similarity_score=0.5,
                        mmr_score=0.5,
                    )
                ],
                top_n=1,
            )
        self.assertNotIn("secret-cohere", str(ctx.exception))

        # Cohere rate limit -> 429 on API route
        rate_client = MagicMock()
        rate_client.rerank.side_effect = TooManyRequestsError(body={"message": "Rate limit"})
        rate_reranker = CohereRerankerService(api_key="test", client=rate_client)
        mock_embed = MagicMock()
        mock_embed.embed_query.return_value = [1.0, 0.0]
        mock_store = MagicMock()
        mock_store.similarity_search.return_value = [
            _make_match("c1", 0.9, "Some text", [1.0, 0.0])
        ]
        service_rate = RetrievalService(
            embedding_service=mock_embed,
            vector_store=mock_store,
            reranker_service=rate_reranker,
        )
        with self.assertRaises(HTTPException) as ctx_429:
            search_chunks(RetrievalSearchRequest(question="test"), service=service_rate)
        self.assertEqual(ctx_429.exception.status_code, 429)

        # Qdrant failure -> 502 on API route
        failing_store = MagicMock()
        failing_store.similarity_search.side_effect = VectorStoreConnectionError("Qdrant down")
        service_qdrant_down = RetrievalService(
            embedding_service=mock_embed,
            vector_store=failing_store,
            reranker_service=MagicMock(),
        )
        with self.assertRaises(HTTPException) as ctx_502:
            search_chunks(RetrievalSearchRequest(question="test"), service=service_qdrant_down)
        self.assertEqual(ctx_502.exception.status_code, 502)

        # Missing Gemini credentials -> 503 on API route
        failing_embed = MagicMock()
        failing_embed.embed_query.side_effect = EmbeddingConfigurationError("GEMINI_API_KEY missing")
        service_no_gemini = RetrievalService(
            embedding_service=failing_embed,
            vector_store=mock_store,
            reranker_service=MagicMock(),
        )
        with self.assertRaises(HTTPException) as ctx_503:
            search_chunks(RetrievalSearchRequest(question="test"), service=service_no_gemini)
        self.assertEqual(ctx_503.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()

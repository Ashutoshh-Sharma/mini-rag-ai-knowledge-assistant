import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException

from app.api.documents import inspect_document_chunks
from app.core.config import Settings
from app.main import app
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.utils.text_cleaner import clean_text


class ChunkingServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunker = ChunkingService(chunk_size=1000, chunk_overlap=120)

    def test_empty_text_returns_no_chunks(self) -> None:
        self.assertEqual(
            self.chunker.chunk_text("", "doc-1", "Empty", "pasted_text"), []
        )
        self.assertEqual(
            self.chunker.chunk_text("   \n\n\t  ", "doc-1", "Blank", "pasted_text"), []
        )

    def test_short_text_single_chunk(self) -> None:
        text = "Mini RAG retrieves relevant document passages before generating an answer."
        chunks = self.chunker.chunk_text(text, "doc-short", "Short Doc", "pasted_text")
        self.assertEqual(len(chunks), 1)
        chunk = chunks[0]
        self.assertEqual(chunk.chunk_index, 0)
        self.assertEqual(chunk.document_id, "doc-short")
        self.assertEqual(chunk.document_title, "Short Doc")
        self.assertEqual(chunk.source, "pasted_text")
        self.assertEqual(chunk.section, "General")
        self.assertEqual(chunk.start_position, 0)
        self.assertEqual(chunk.end_position, len(text))
        self.assertEqual(chunk.text, text)
        self.assertEqual(chunk.token_count, self.chunker.count_tokens(chunk.text))
        self.assertLess(chunk.token_count, 50)

    def test_text_cleaning_preserves_meaningful_formatting(self) -> None:
        raw = (
            "#   System   Architecture  \r\n\r\n\r\n\r\n"
            "First   paragraph\twith   extra   spaces.\r\n\r\n"
            "-   Bullet   one\r\n"
            "  -   Nested   bullet"
        )
        cleaned = clean_text(raw)
        self.assertIn("# System Architecture\n\n", cleaned)
        self.assertIn("First paragraph with extra spaces.\n\n", cleaned)
        self.assertIn("- Bullet one\n  - Nested bullet", cleaned)
        self.assertNotIn("\r", cleaned)
        self.assertNotIn("\n\n\n", cleaned)

    def test_long_text_with_default_1000_token_target_and_120_overlap(self) -> None:
        # Build ~2,400+ tokens across structured sections and paragraphs.
        sec1_paras = [
            (
                f"Paragraph {i} in overview explains how retrieval pipelines clean text, "
                "preserve paragraph boundaries, and maintain context across adjacent windows "
                "for accurate semantic matching in production systems."
            )
            for i in range(1, 35)
        ]
        sec2_paras = [
            (
                f"Paragraph {i} in indexing covers embedding generation, token budgets, "
                "cosine similarity ranking, and citation tracking back to source documents."
            )
            for i in range(1, 35)
        ]
        doc_text = (
            "# Overview\n\n"
            + "\n\n".join(sec1_paras)
            + "\n\n# Indexing Pipeline\n\n"
            + "\n\n".join(sec2_paras)
        )

        chunks = self.chunker.chunk_text(
            doc_text, "doc-long", "RAG Design", "design.pdf"
        )
        self.assertGreaterEqual(len(chunks), 2)

        chunk_ids = {c.chunk_id for c in chunks}
        self.assertEqual(len(chunk_ids), len(chunks))

        cleaned = clean_text(doc_text)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.chunk_index, idx)
            self.assertEqual(chunk.document_id, "doc-long")
            self.assertEqual(chunk.document_title, "RAG Design")
            self.assertEqual(chunk.source, "design.pdf")
            self.assertGreater(chunk.token_count, 0)
            self.assertLessEqual(chunk.token_count, 1000)
            self.assertEqual(chunk.token_count, self.chunker.count_tokens(chunk.text))
            self.assertEqual(
                cleaned[chunk.start_position : chunk.end_position], chunk.text
            )

        # Verify section preservation and overlapping positions between consecutive chunks.
        sections = [c.section for c in chunks]
        self.assertTrue(any("Overview" in s for s in sections))
        self.assertTrue(any("Indexing Pipeline" in s for s in sections))

        # Cross-section chunk must include both sections rather than dropping the second.
        cross_chunker = ChunkingService(chunk_size=120, chunk_overlap=10)
        cross_doc = (
            "## Alpha Section\n\n"
            "Alpha section discusses initial setup details briefly.\n\n"
            "## Beta Section\n\n"
            "Beta section defines the failover quorum of five out of seven nodes."
        )
        cross_chunks = cross_chunker.chunk_text(
            cross_doc, "doc-cross", "Cross", "pasted_text"
        )
        self.assertEqual(len(cross_chunks), 1)
        self.assertEqual(cross_chunks[0].section, "Alpha Section / Beta Section")

        for prev, curr in zip(chunks, chunks[1:]):
            self.assertLess(curr.start_position, prev.end_position)
            overlap_text = cleaned[curr.start_position : prev.end_position]
            overlap_tokens = self.chunker.count_tokens(overlap_text)
            self.assertGreater(overlap_tokens, 0)
            self.assertLessEqual(overlap_tokens, 160)

    def test_paragraph_boundaries_preserved_when_fitting(self) -> None:
        chunker = ChunkingService(chunk_size=40, chunk_overlap=5)
        p1 = (
            "Alpha paragraph explains retrieval architecture clearly and remains "
            "completely intact inside the first chunk without splitting mid-paragraph "
            "or cutting off any trailing clauses."
        )
        p2 = (
            "Beta paragraph describes token-aware boundary detection in detail so that "
            "separate paragraphs stay whole whenever each individual paragraph fits "
            "within the configured token budget."
        )
        p3 = (
            "Gamma paragraph summarizes metadata preservation and section tracking "
            "for downstream indexing stages across the Mini RAG pipeline."
        )
        text = f"{p1}\n\n{p2}\n\n{p3}"

        chunks = chunker.chunk_text(text, "doc-para", "Paragraph Test", "pasted_text")
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].text, p1)
        for c in chunks:
            self.assertLessEqual(c.token_count, 40)

    def test_long_single_paragraph_and_long_sentence_handled(self) -> None:
        chunker = ChunkingService(chunk_size=100, chunk_overlap=15)
        long_paragraph = " ".join(
            f"Sentence number {i} discusses token-aware chunking without splitting sentences."
            for i in range(1, 30)
        )
        chunks = chunker.chunk_text(
            long_paragraph, "doc-long-para", "Long Paragraph", "pasted_text"
        )
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(chunk.token_count, 100)
            self.assertGreater(chunk.token_count, 0)

        # Also verify an unbroken single sentence exceeding chunk_size splits safely.
        run_on = " ".join(["tokenword"] * 220)
        run_on_chunks = chunker.chunk_text(
            run_on, "doc-runon", "Run-on", "pasted_text"
        )
        self.assertGreater(len(run_on_chunks), 1)
        for chunk in run_on_chunks:
            self.assertLessEqual(chunk.token_count, 100)

    def test_dev_inspection_endpoint_and_storage_pipeline(self) -> None:
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/documents/{document_id}/chunks", paths)

        with tempfile.TemporaryDirectory() as tmp:
            class _StubEmbed:
                def embed_chunks(self, chunks):
                    return [[0.2] * 8 for _ in chunks]

            class _StubStore:
                def upsert_chunks(self, chunks, embeddings):
                    return len(chunks)

                def delete_by_document_id(self, document_id):
                    pass

            service = DocumentService(
                data_dir=Path(tmp),
                embedding_service=_StubEmbed(),
                vector_store=_StubStore(),
            )
            doc = service.ingest_text(
                title="Pipeline Doc",
                text="# Intro\n\nThis is a clean test document for chunk inspection.",
            )
            self.assertEqual(doc.status, "indexed")
            self.assertEqual(doc.chunk_count, 1)

            dev_settings = Settings(app_env="development")
            with patch("app.api.documents.settings", dev_settings):
                res = inspect_document_chunks(
                    document_id=doc.document_id, service=service
                )
            self.assertEqual(res.document_id, doc.document_id)
            self.assertEqual(res.total_chunks, 1)
            self.assertEqual(res.chunks[0].section, "Intro")

            prod_settings = Settings(app_env="production")
            with patch("app.api.documents.settings", prod_settings):
                with self.assertRaises(HTTPException) as ctx:
                    inspect_document_chunks(
                        document_id=doc.document_id, service=service
                    )
                self.assertEqual(ctx.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()

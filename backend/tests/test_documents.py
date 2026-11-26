import io
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException
from pypdf import PdfWriter

from app.api.documents import (
    delete_document,
    ingest_text_document,
    list_documents,
)
from app.main import app
from app.schemas.document import TextIngestRequest
from app.services.document_service import (
    DocumentService,
    DocumentTooLargeError,
    DocumentValidationError,
)


class _StubEmbeddingService:
    def embed_chunks(self, chunks):
        return [[0.1] * 8 for _ in chunks]


class _StubVectorStore:
    def __init__(self):
        self.upserted = []
        self.deleted_ids = []

    def upsert_chunks(self, chunks, embeddings):
        self.upserted.append((chunks, embeddings))
        return len(chunks)

    def delete_by_document_id(self, document_id):
        self.deleted_ids.append(document_id)


def build_text_pdf_bytes(text: str = "Hello Mini RAG PDF content.") -> bytes:
    """Build a minimal valid single-page PDF containing extractable text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")

    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R "
            b"/MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]

    buffer = io.BytesIO()
    buffer.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(buffer.tell())
        buffer.write(obj)

    xref_pos = buffer.tell()
    buffer.write(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    buffer.write(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buffer.write(f"{offset:010d} 00000 n \n".encode("latin-1"))

    buffer.write(
        (
            f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return buffer.getvalue()


def build_blank_pdf_bytes() -> bytes:
    """Build a valid PDF with a blank page containing no extractable text."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


class DocumentIngestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.stub_embeddings = _StubEmbeddingService()
        self.stub_vector_store = _StubVectorStore()
        self.service = DocumentService(
            data_dir=Path(self.temp_dir.name),
            max_upload_size_bytes=1024 * 1024,
            embedding_service=self.stub_embeddings,
            vector_store=self.stub_vector_store,
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_routes_registered(self) -> None:
        paths = set(app.openapi()["paths"].keys())
        self.assertIn("/api/documents/ingest", paths)
        self.assertIn("/api/documents/upload", paths)
        self.assertIn("/api/documents", paths)
        self.assertIn("/api/documents/{document_id}", paths)

    def test_1_valid_pasted_text(self) -> None:
        payload = TextIngestRequest(
            title="  RAG Architecture Notes  ",
            text="  Retrieval-Augmented Generation combines search with LLMs.  ",
        )
        doc = ingest_text_document(payload=payload, service=self.service)
        self.assertTrue(doc.document_id)
        self.assertEqual(doc.title, "RAG Architecture Notes")
        self.assertEqual(doc.source, "pasted_text")
        self.assertEqual(doc.file_type, "text")
        self.assertEqual(doc.status, "indexed")
        self.assertGreaterEqual(doc.chunk_count, 1)
        self.assertEqual(
            doc.extracted_text,
            "Retrieval-Augmented Generation combines search with LLMs.",
        )
        self.assertTrue(doc.created_at)

    def test_2_empty_text_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TextIngestRequest(title="Valid Title", text="   \n\t  ")

    def test_6_missing_document_title_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TextIngestRequest(title="   ", text="Valid body text.")

    def test_3_valid_pdf_upload(self) -> None:
        pdf_bytes = build_text_pdf_bytes("Mini RAG PDF ingestion works.")
        doc = self.service.ingest_pdf(
            file_bytes=pdf_bytes,
            filename="guide.pdf",
            content_type="application/pdf",
            title="Engineering Guide",
        )
        self.assertTrue(doc.document_id)
        self.assertEqual(doc.title, "Engineering Guide")
        self.assertEqual(doc.source, "guide.pdf")
        self.assertEqual(doc.file_type, "pdf")
        self.assertEqual(doc.status, "indexed")
        self.assertGreaterEqual(doc.chunk_count, 1)
        self.assertIn("Mini RAG PDF ingestion works.", doc.extracted_text)

    def test_duplicate_filenames_and_path_sanitization(self) -> None:
        pdf_bytes = build_text_pdf_bytes("Version 1")
        doc1 = self.service.ingest_pdf(
            file_bytes=pdf_bytes,
            filename="../../report.pdf",
            content_type="application/pdf",
            title=None,
        )
        doc2 = self.service.ingest_pdf(
            file_bytes=pdf_bytes,
            filename="C:\\fakepath\\report.pdf",
            content_type="application/pdf",
            title=None,
        )
        self.assertNotEqual(doc1.document_id, doc2.document_id)
        self.assertEqual(doc1.source, "report.pdf")
        self.assertEqual(doc2.source, "report.pdf")
        listed = list_documents(service=self.service)
        self.assertEqual(listed.total, 2)

    def test_4_invalid_file_type_rejected(self) -> None:
        with self.assertRaises(DocumentValidationError) as ctx:
            self.service.ingest_pdf(
                file_bytes=b"Plain text",
                filename="notes.txt",
                content_type="text/plain",
                title="Bad File",
            )
        self.assertNotIn(self.temp_dir.name, str(ctx.exception))

    def test_5_unreadable_or_blank_pdf_rejected(self) -> None:
        with self.assertRaises(DocumentValidationError):
            self.service.ingest_pdf(
                file_bytes=b"%PDF-1.4\ncorrupt-bytes",
                filename="broken.pdf",
                content_type="application/pdf",
                title="Corrupt",
            )

        with self.assertRaises(DocumentValidationError):
            self.service.ingest_pdf(
                file_bytes=build_blank_pdf_bytes(),
                filename="blank.pdf",
                content_type="application/pdf",
                title="Blank",
            )

    def test_oversized_pdf_rejected(self) -> None:
        tiny_service = DocumentService(
            data_dir=Path(self.temp_dir.name),
            max_upload_size_bytes=50,
            embedding_service=self.stub_embeddings,
            vector_store=self.stub_vector_store,
        )
        pdf_bytes = build_text_pdf_bytes("Larger than 50 bytes.")
        with self.assertRaises(DocumentTooLargeError):
            tiny_service.ingest_pdf(
                file_bytes=pdf_bytes,
                filename="large.pdf",
                content_type="application/pdf",
                title="Large",
            )

    def test_7_and_8_list_and_delete_documents(self) -> None:
        doc = ingest_text_document(
            payload=TextIngestRequest(title="Doc 1", text="Body 1"),
            service=self.service,
        )
        pdf_doc = self.service.ingest_pdf(
            file_bytes=build_text_pdf_bytes("Body 2"),
            filename="doc2.pdf",
            content_type="application/pdf",
            title="Doc 2",
        )

        listed = list_documents(service=self.service)
        self.assertEqual(listed.total, 2)
        ids = {d.document_id for d in listed.documents}
        self.assertEqual(ids, {doc.document_id, pdf_doc.document_id})

        deleted = delete_document(document_id=pdf_doc.document_id, service=self.service)
        self.assertEqual(deleted.status, "deleted")
        self.assertEqual(deleted.document_id, pdf_doc.document_id)

        after_delete = list_documents(service=self.service)
        self.assertEqual(after_delete.total, 1)
        self.assertEqual(after_delete.documents[0].document_id, doc.document_id)
        self.assertFalse(
            (Path(self.temp_dir.name) / "uploads" / f"{pdf_doc.document_id}.pdf").exists()
        )
        self.assertFalse(
            (Path(self.temp_dir.name) / "chunks" / f"{pdf_doc.document_id}.json").exists()
        )

        with self.assertRaises(HTTPException) as ctx:
            delete_document(document_id=pdf_doc.document_id, service=self.service)
        self.assertEqual(ctx.exception.status_code, 404)


if __name__ == "__main__":
    unittest.main()

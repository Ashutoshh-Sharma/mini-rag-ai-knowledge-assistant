import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from app.core.config import settings
from app.schemas.chunk import DocumentChunk
from app.schemas.document import DocumentMetadata
from app.services.chunking_service import ChunkingService, get_chunking_service
from app.services.embedding_service import (
    EmbeddingServiceError,
    GeminiEmbeddingService,
    get_embedding_service,
)
from app.services.vector_store import (
    QdrantVectorStore,
    VectorStoreError,
    get_vector_store,
)
from app.utils.pdf_extractor import (
    PDFExtractionError,
    extract_text_from_pdf,
    sanitize_filename,
)
from app.utils.text_cleaner import clean_text

ALLOWED_PDF_MIME_TYPES = frozenset({"application/pdf", "application/x-pdf"})


class DocumentServiceError(Exception):
    """Base error for document ingestion operations."""


class DocumentValidationError(DocumentServiceError):
    """Raised when document input or file metadata fails validation."""


class DocumentTooLargeError(DocumentServiceError):
    """Raised when an uploaded file exceeds the configured size limit."""


class DocumentProcessingError(DocumentServiceError):
    """Raised when text extraction, chunking, or storage fails."""


class DocumentNotFoundError(DocumentServiceError):
    """Raised when a requested document cannot be found."""


class DocumentService:
    """Manages ingestion: extraction, cleaning, chunking, embeddings, and Qdrant storage."""

    def __init__(
        self,
        data_dir: Path | None = None,
        max_upload_size_bytes: int | None = None,
        chunking_service: ChunkingService | None = None,
        embedding_service: GeminiEmbeddingService | None = None,
        vector_store: QdrantVectorStore | None = None,
    ) -> None:
        self._data_dir = data_dir or settings.data_dir
        self._max_upload_size_bytes = (
            max_upload_size_bytes
            if max_upload_size_bytes is not None
            else settings.max_upload_size_bytes
        )
        self._chunking_service = chunking_service or get_chunking_service()
        self._embedding_service = embedding_service or get_embedding_service()
        self._vector_store = vector_store or get_vector_store()
        self._documents_dir = self._data_dir / "documents"
        self._uploads_dir = self._data_dir / "uploads"
        self._chunks_dir = self._data_dir / "chunks"

    def _ensure_directories(self) -> None:
        self._documents_dir.mkdir(parents=True, exist_ok=True)
        self._uploads_dir.mkdir(parents=True, exist_ok=True)
        self._chunks_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate_document_id(document_id: str) -> str:
        try:
            parsed = uuid.UUID(document_id)
        except (ValueError, AttributeError) as exc:
            raise DocumentNotFoundError("Document not found.") from exc
        return str(parsed)

    @staticmethod
    def _resolve_title(raw_title: str | None, fallback_filename: str | None = None) -> str:
        cleaned = (raw_title or "").strip()
        if not cleaned and fallback_filename:
            cleaned = Path(fallback_filename).stem.strip()
        if not cleaned:
            raise DocumentValidationError("Document title is required.")
        if len(cleaned) > 255:
            raise DocumentValidationError(
                "Document title must be 255 characters or fewer."
            )
        return cleaned

    def _save_metadata(self, document: DocumentMetadata) -> None:
        self._ensure_directories()
        target = self._documents_dir / f"{document.document_id}.json"
        temp_target = self._documents_dir / f"{document.document_id}.json.tmp"
        try:
            temp_target.write_text(
                json.dumps(document.model_dump(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp_target.replace(target)
        except OSError as exc:
            if temp_target.exists():
                temp_target.unlink(missing_ok=True)
            raise DocumentProcessingError(
                "Unable to store document metadata."
            ) from exc

    def _save_chunks(self, document_id: str, chunks: list[DocumentChunk]) -> None:
        self._ensure_directories()
        target = self._chunks_dir / f"{document_id}.json"
        temp_target = self._chunks_dir / f"{document_id}.json.tmp"
        try:
            payload = [chunk.model_dump() for chunk in chunks]
            temp_target.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp_target.replace(target)
        except OSError as exc:
            if temp_target.exists():
                temp_target.unlink(missing_ok=True)
            raise DocumentProcessingError(
                "Unable to store document chunks."
            ) from exc

    def _persist_document_and_chunks(
        self,
        document_id: str,
        title: str,
        source: str,
        file_type: str,
        raw_text: str,
    ) -> DocumentMetadata:
        cleaned_text = clean_text(raw_text)
        if not cleaned_text:
            raise DocumentValidationError(
                "Document text is required and cannot be empty."
            )

        chunks = self._chunking_service.chunk_text(
            raw_text=cleaned_text,
            document_id=document_id,
            document_title=title,
            source=source,
        )
        if not chunks:
            raise DocumentValidationError(
                "Document produced no valid chunks for embedding."
            )

        # Generate Gemini embeddings and upsert into Qdrant Cloud before committing locally.
        embeddings = self._embedding_service.embed_chunks(chunks)
        self._vector_store.upsert_chunks(chunks, embeddings)

        document = DocumentMetadata(
            document_id=document_id,
            title=title,
            source=source,
            file_type=file_type,
            created_at=datetime.now(timezone.utc).isoformat(),
            extracted_text=cleaned_text,
            status="indexed",
            chunk_count=len(chunks),
        )

        try:
            self._save_chunks(document_id, chunks)
            self._save_metadata(document)
        except Exception:
            # Roll back Qdrant vectors and partial local files to prevent half-ingested state.
            (self._chunks_dir / f"{document_id}.json").unlink(missing_ok=True)
            (self._documents_dir / f"{document_id}.json").unlink(missing_ok=True)
            try:
                self._vector_store.delete_by_document_id(document_id)
            except VectorStoreError:
                pass
            raise

        return document

    def ingest_text(self, title: str, text: str) -> DocumentMetadata:
        """Validate, clean, chunk, embed, and store a plain-text document."""
        resolved_title = self._resolve_title(title)
        if not (text or "").strip():
            raise DocumentValidationError(
                "Document text is required and cannot be empty."
            )

        return self._persist_document_and_chunks(
            document_id=str(uuid.uuid4()),
            title=resolved_title,
            source="pasted_text",
            file_type="text",
            raw_text=text,
        )

    def ingest_pdf(
        self,
        file_bytes: bytes,
        filename: str | None,
        content_type: str | None,
        title: str | None = None,
    ) -> DocumentMetadata:
        """Validate, extract, clean, chunk, embed, and store an uploaded PDF."""
        safe_filename = sanitize_filename(filename)
        if not safe_filename or not safe_filename.lower().endswith(".pdf"):
            raise DocumentValidationError(
                "Invalid file type. Only PDF files (.pdf) are supported."
            )

        normalized_mime = (content_type or "").split(";")[0].strip().lower()
        if normalized_mime not in ALLOWED_PDF_MIME_TYPES:
            raise DocumentValidationError(
                "Invalid MIME type. Only application/pdf files are supported."
            )

        if not file_bytes:
            raise DocumentValidationError("Uploaded PDF file is empty.")

        if len(file_bytes) > self._max_upload_size_bytes:
            max_mb = round(self._max_upload_size_bytes / (1024 * 1024), 2)
            raise DocumentTooLargeError(
                f"File exceeds the maximum allowed size of {max_mb:g} MB."
            )

        try:
            extracted_text = extract_text_from_pdf(file_bytes)
        except PDFExtractionError as exc:
            raise DocumentValidationError(str(exc)) from exc

        resolved_title = self._resolve_title(title, fallback_filename=safe_filename)
        document_id = str(uuid.uuid4())

        self._ensure_directories()
        upload_path = self._uploads_dir / f"{document_id}.pdf"
        try:
            upload_path.write_bytes(file_bytes)
        except OSError as exc:
            raise DocumentProcessingError(
                "Unable to store uploaded PDF file."
            ) from exc

        try:
            return self._persist_document_and_chunks(
                document_id=document_id,
                title=resolved_title,
                source=safe_filename,
                file_type="pdf",
                raw_text=extracted_text,
            )
        except Exception:
            upload_path.unlink(missing_ok=True)
            raise

    def list_documents(self) -> list[DocumentMetadata]:
        """Return all ingested documents ordered by creation time descending."""
        if not self._documents_dir.exists():
            return []

        documents: list[DocumentMetadata] = []
        for entry in self._documents_dir.glob("*.json"):
            try:
                raw = json.loads(entry.read_text(encoding="utf-8"))
                documents.append(DocumentMetadata(**raw))
            except (OSError, ValueError, TypeError):
                continue

        documents.sort(key=lambda doc: doc.created_at, reverse=True)
        return documents

    def get_document_chunks(
        self, document_id: str
    ) -> tuple[DocumentMetadata, list[DocumentChunk]]:
        """Load metadata and generated chunks for an ingested document."""
        valid_id = self._validate_document_id(document_id)
        metadata_path = self._documents_dir / f"{valid_id}.json"
        chunks_path = self._chunks_dir / f"{valid_id}.json"

        if not metadata_path.exists():
            raise DocumentNotFoundError("Document not found.")

        try:
            doc = DocumentMetadata(
                **json.loads(metadata_path.read_text(encoding="utf-8"))
            )
            if chunks_path.exists():
                raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
                chunks = [DocumentChunk(**item) for item in raw_chunks]
            else:
                chunks = []
            return doc, chunks
        except (OSError, ValueError, TypeError) as exc:
            raise DocumentProcessingError("Unable to load document chunks.") from exc

    def delete_document(self, document_id: str) -> None:
        """Delete a document from Qdrant Cloud and local storage."""
        valid_id = self._validate_document_id(document_id)
        metadata_path = self._documents_dir / f"{valid_id}.json"
        upload_path = self._uploads_dir / f"{valid_id}.pdf"
        chunks_path = self._chunks_dir / f"{valid_id}.json"

        if (
            not metadata_path.exists()
            and not upload_path.exists()
            and not chunks_path.exists()
        ):
            raise DocumentNotFoundError("Document not found.")

        # Delete vectors from Qdrant Cloud first; never silently ignore failures.
        self._vector_store.delete_by_document_id(valid_id)

        try:
            metadata_path.unlink(missing_ok=True)
            upload_path.unlink(missing_ok=True)
            chunks_path.unlink(missing_ok=True)
        except OSError as exc:
            raise DocumentProcessingError("Unable to delete document.") from exc


def get_document_service() -> DocumentService:
    """FastAPI dependency returning the configured DocumentService."""
    return DocumentService()

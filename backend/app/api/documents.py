from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.core.config import settings
from app.schemas.chunk import DocumentChunksResponse
from app.schemas.document import (
    DocumentDeleteResponse,
    DocumentListResponse,
    DocumentMetadata,
    TextIngestRequest,
)
from app.services.document_service import (
    DocumentNotFoundError,
    DocumentProcessingError,
    DocumentService,
    DocumentTooLargeError,
    DocumentValidationError,
    get_document_service,
)
from app.services.embedding_service import (
    EmbeddingConfigurationError,
    EmbeddingRateLimitError,
    EmbeddingServiceError,
)
from app.services.vector_store import (
    VectorStoreConfigurationError,
    VectorStoreError,
)

router = APIRouter(prefix="/documents", tags=["documents"])


def _raise_provider_http_error(exc: Exception) -> None:
    if isinstance(exc, EmbeddingRateLimitError):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    if isinstance(exc, (EmbeddingConfigurationError, VectorStoreConfigurationError)):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    if isinstance(exc, (EmbeddingServiceError, VectorStoreError)):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.post(
    "/ingest",
    response_model=DocumentMetadata,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest pasted plain text",
)
def ingest_text_document(
    payload: TextIngestRequest,
    service: DocumentService = Depends(get_document_service),
) -> DocumentMetadata:
    """Validate, clean, chunk, embed, and store a plain-text document."""
    try:
        return service.ingest_text(title=payload.title, text=payload.text)
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (EmbeddingServiceError, VectorStoreError) as exc:
        _raise_provider_http_error(exc)
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post(
    "/upload",
    response_model=DocumentMetadata,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a PDF document",
)
async def upload_pdf_document(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    service: DocumentService = Depends(get_document_service),
) -> DocumentMetadata:
    """Validate, extract, clean, chunk, embed, and store an uploaded PDF."""
    max_bytes = settings.max_upload_size_bytes
    try:
        # Read at most max_bytes + 1 to enforce size limits before loading huge files.
        file_bytes = await file.read(max_bytes + 1)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to read uploaded file.",
        ) from exc
    finally:
        await file.close()

    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"File exceeds the maximum allowed size of "
                f"{settings.max_upload_size_mb} MB."
            ),
        )

    try:
        return service.ingest_pdf(
            file_bytes=file_bytes,
            filename=file.filename,
            content_type=file.content_type,
            title=title,
        )
    except DocumentTooLargeError as exc:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=str(exc),
        ) from exc
    except DocumentValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except (EmbeddingServiceError, VectorStoreError) as exc:
        _raise_provider_http_error(exc)
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List ingested documents",
)
def list_documents(
    service: DocumentService = Depends(get_document_service),
) -> DocumentListResponse:
    """Return all ingested documents and their metadata."""
    documents = service.list_documents()
    return DocumentListResponse(documents=documents, total=len(documents))


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete an ingested document",
)
def delete_document(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentDeleteResponse:
    """Delete a document from Qdrant Cloud and local storage."""
    try:
        service.delete_document(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except (EmbeddingServiceError, VectorStoreError) as exc:
        _raise_provider_http_error(exc)
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return DocumentDeleteResponse(
        status="deleted",
        document_id=document_id,
        message="Document deleted successfully.",
    )


@router.get(
    "/{document_id}/chunks",
    response_model=DocumentChunksResponse,
    summary="Inspect generated chunks for a document (development only)",
)
def inspect_document_chunks(
    document_id: str,
    service: DocumentService = Depends(get_document_service),
) -> DocumentChunksResponse:
    """Development-only endpoint to inspect chunks generated for a document."""
    if not settings.is_development:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Chunk inspection endpoint is available only in development mode.",
        )

    try:
        document, chunks = service.get_document_chunks(document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return DocumentChunksResponse(
        document_id=document.document_id,
        document_title=document.title,
        total_chunks=len(chunks),
        chunks=chunks,
    )

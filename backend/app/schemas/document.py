from pydantic import BaseModel, Field, field_validator


class TextIngestRequest(BaseModel):
    """Request payload for ingesting pasted plain text."""

    title: str = Field(..., max_length=255, description="Document title")
    text: str = Field(..., description="Plain text content to ingest")

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Document title is required and cannot be empty.")
        return cleaned

    @field_validator("text")
    @classmethod
    def validate_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Document text is required and cannot be empty.")
        return cleaned


class DocumentMetadata(BaseModel):
    """Metadata and extracted content for an ingested document."""

    document_id: str
    title: str
    source: str
    file_type: str
    created_at: str
    extracted_text: str
    status: str
    chunk_count: int = 0


class DocumentListResponse(BaseModel):
    """Response payload containing ingested documents."""

    documents: list[DocumentMetadata]
    total: int


class DocumentDeleteResponse(BaseModel):
    """Response payload returned after deleting a document."""

    status: str
    document_id: str
    message: str

from pydantic import BaseModel


class DocumentChunk(BaseModel):
    """Schema for a single token-aware document chunk and its metadata."""

    chunk_id: str
    document_id: str
    document_title: str
    source: str
    section: str
    chunk_index: int
    start_position: int
    end_position: int
    token_count: int
    text: str


class DocumentChunksResponse(BaseModel):
    """Response payload for inspecting generated chunks of a document."""

    document_id: str
    document_title: str
    total_chunks: int
    chunks: list[DocumentChunk]


from pydantic import BaseModel, Field


class VectorChunkPayload(BaseModel):
    """Metadata payload stored alongside each chunk vector in Qdrant."""

    chunk_id: str
    document_id: str
    document_title: str
    source: str
    section: str
    chunk_index: int
    token_count: int
    text: str


class VectorSearchMatch(BaseModel):
    """Single similarity search result returned by Qdrant."""

    chunk_id: str
    score: float
    payload: VectorChunkPayload
    vector: list[float] | None = Field(default=None, exclude=True)

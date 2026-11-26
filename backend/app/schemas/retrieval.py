from pydantic import BaseModel, Field, field_validator


class RetrievalSearchRequest(BaseModel):
    """Request payload for semantic retrieval and reranking."""

    question: str = Field(..., max_length=2000, description="User search question")
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=50,
        description="Optional candidate count for initial vector retrieval",
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question is required and cannot be empty.")
        return cleaned


class RetrievedChunk(BaseModel):
    """Chunk candidate returned from Qdrant vector search and MMR scoring."""

    chunk_id: str
    document_id: str
    document_title: str
    source: str
    section: str
    chunk_index: int
    token_count: int
    text: str
    similarity_score: float
    mmr_score: float | None = None
    selected_by_mmr: bool = False


class RerankedChunk(BaseModel):
    """Final chunk selected and scored by the Cohere reranker."""

    chunk_id: str
    document_id: str
    document_title: str
    source: str
    section: str
    chunk_index: int
    token_count: int
    text: str
    similarity_score: float
    mmr_score: float | None = None
    relevance_score: float
    rerank_rank: int


class RetrievalSearchResponse(BaseModel):
    """Response payload containing initial candidates, reranked chunks, and timing."""

    question: str
    top_k: int
    final_k: int
    mmr_lambda: float
    retrieved_chunks: list[RetrievedChunk]
    reranked_chunks: list[RerankedChunk]
    total_retrieved: int
    total_reranked: int
    duration_ms: float


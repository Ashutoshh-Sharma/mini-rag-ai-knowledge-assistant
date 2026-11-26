from pydantic import BaseModel, Field, field_validator


class ChatQueryRequest(BaseModel):
    """Request payload for grounded RAG question answering."""

    question: str = Field(..., max_length=2000, description="User question")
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


class Citation(BaseModel):
    """Source citation constructed strictly from retrieved chunk metadata."""

    source_number: int
    document_title: str
    source: str
    section: str
    chunk_id: str
    relevant_snippet: str
    relevance_score: float


class SourceSnippet(BaseModel):
    """Retrieved and reranked context snippet inspected for the answer."""

    source_number: int
    chunk_id: str
    document_id: str
    document_title: str
    source: str
    section: str
    chunk_index: int
    similarity_score: float
    mmr_score: float | None = None
    relevance_score: float
    snippet: str


class RetrievalInfo(BaseModel):
    """Summary of the retrieval and reranking stage."""

    top_k: int
    final_k: int
    mmr_lambda: float
    total_retrieved: int
    total_reranked: int
    retrieval_duration_ms: float


class TokenUsage(BaseModel):
    """Token usage reported by the LLM provider (when returned)."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    is_approximate: bool = False


class CostEstimate(BaseModel):
    """Estimated request cost clearly labeled as an estimate."""

    estimated_cost_usd: float
    input_cost_usd: float
    output_cost_usd: float
    pricing_model: str
    is_estimate: bool = True
    disclaimer: str


class ChatQueryResponse(BaseModel):
    """Grounded RAG answer response with citations, retrieval details, and metrics."""

    question: str
    answer: str
    answered: bool
    model: str | None = None
    citations: list[Citation]
    source_snippets: list[SourceSnippet]
    retrieval_info: RetrievalInfo
    token_usage: TokenUsage | None = None
    cost_estimate: CostEstimate | None = None
    duration_ms: float


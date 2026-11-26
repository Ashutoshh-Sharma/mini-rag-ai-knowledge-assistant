from pydantic import BaseModel


class ChunkingConfigStatus(BaseModel):
    tokenizer_encoding: str
    chunk_size_tokens: int
    chunk_overlap_tokens: int


class EmbeddingConfigStatus(BaseModel):
    model: str
    dimensions: int
    batch_size: int
    configured: bool


class VectorStoreConfigStatus(BaseModel):
    collection_name: str
    distance: str
    configured: bool


class RetrievalConfigStatus(BaseModel):
    rerank_model: str
    cohere_configured: bool
    top_k: int
    final_k: int
    mmr_lambda: float


class LLMConfigStatus(BaseModel):
    model: str
    timeout_seconds: float
    max_completion_tokens: int
    temperature: float
    min_relevance_score: float
    configured: bool


class SystemStatusResponse(BaseModel):
    """Non-secret runtime system status and pipeline configuration."""

    status: str
    app_name: str
    environment: str
    version: str
    timestamp: str
    chunking: ChunkingConfigStatus
    embedding: EmbeddingConfigStatus
    vector_store: VectorStoreConfigStatus
    retrieval: RetrievalConfigStatus
    llm: LLMConfigStatus


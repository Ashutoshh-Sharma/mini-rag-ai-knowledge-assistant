from dataclasses import dataclass
from pathlib import Path
import os
from dotenv import load_dotenv

# Resolve repository root (.env at root, with fallback to backend/.env)
ROOT_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = Path(__file__).resolve().parents[2]

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env", override=False)


def _parse_cors_origins(raw_origins: str) -> list[str]:
    origins: list[str] = []
    for origin in raw_origins.split(","):
        cleaned = origin.strip().rstrip("/")
        if cleaned:
            origins.append(cleaned)
    return origins


def _resolve_data_dir(raw_path: str) -> Path:
    candidate = Path(raw_path.strip() or "data")
    if candidate.is_absolute():
        return candidate
    return (BACKEND_DIR / candidate).resolve()


def _parse_positive_int(raw_value: str, default: int) -> int:
    try:
        parsed = int(raw_value)
        return parsed if parsed > 0 else default
    except (TypeError, ValueError):
        return default


def _parse_non_negative_int(raw_value: str, default: int) -> int:
    try:
        parsed = int(raw_value)
        return parsed if parsed >= 0 else default
    except (TypeError, ValueError):
        return default


def _parse_unit_float(raw_value: str, default: float) -> float:
    try:
        parsed = float(raw_value)
        return parsed if 0.0 <= parsed <= 1.0 else default
    except (TypeError, ValueError):
        return default


def _parse_positive_float(raw_value: str, default: float) -> float:
    try:
        parsed = float(raw_value)
        return parsed if parsed > 0.0 else default
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    app_name: str = os.getenv("APP_NAME", "Mini RAG")
    app_env: str = os.getenv("APP_ENV", "development")
    app_version: str = os.getenv("APP_VERSION", "0.1.0")
    cors_origins: tuple[str, ...] = tuple(
        _parse_cors_origins(
            os.getenv(
                "CORS_ORIGINS",
                "http://localhost:5173,http://127.0.0.1:5173",
            )
        )
    )
    data_dir: Path = _resolve_data_dir(os.getenv("DATA_DIR", "data"))
    max_upload_size_mb: int = _parse_positive_int(
        os.getenv("MAX_UPLOAD_SIZE_MB", "10"), default=10
    )
    tokenizer_encoding: str = os.getenv("TOKENIZER_ENCODING", "cl100k_base")
    chunk_size_tokens: int = _parse_positive_int(
        os.getenv("CHUNK_SIZE_TOKENS", "1000"), default=1000
    )
    chunk_overlap_tokens: int = _parse_non_negative_int(
        os.getenv("CHUNK_OVERLAP_TOKENS", "120"), default=120
    )

    # Google Gemini Embeddings
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_embedding_model: str = os.getenv(
        "GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"
    ).strip()
    gemini_embedding_dimensions: int = _parse_positive_int(
        os.getenv("GEMINI_EMBEDDING_DIMENSIONS", "3072"), default=3072
    )
    gemini_embedding_batch_size: int = _parse_positive_int(
        os.getenv("GEMINI_EMBEDDING_BATCH_SIZE", "50"), default=50
    )

    # Qdrant Cloud Vector Database
    qdrant_url: str = os.getenv("QDRANT_URL", "").strip()
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "").strip()
    qdrant_collection_name: str = os.getenv(
        "QDRANT_COLLECTION_NAME", "mini_rag_chunks"
    ).strip()

    # Retrieval & Cohere Reranking
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "").strip()
    cohere_rerank_model: str = os.getenv(
        "COHERE_RERANK_MODEL", "rerank-v3.5"
    ).strip()
    retrieval_top_k: int = _parse_positive_int(
        os.getenv("RETRIEVAL_TOP_K", "10"), default=10
    )
    final_context_k: int = _parse_positive_int(
        os.getenv("FINAL_CONTEXT_K", "5"), default=5
    )
    mmr_lambda: float = _parse_unit_float(
        os.getenv("MMR_LAMBDA", "0.7"), default=0.7
    )

    # Grounded Answer Generation (Groq)
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
    groq_timeout_seconds: float = _parse_positive_float(
        os.getenv("GROQ_TIMEOUT_SECONDS", "30.0"), default=30.0
    )
    groq_max_completion_tokens: int = _parse_positive_int(
        os.getenv("GROQ_MAX_COMPLETION_TOKENS", "1024"), default=1024
    )
    groq_temperature: float = _parse_unit_float(
        os.getenv("GROQ_TEMPERATURE", "0.1"), default=0.1
    )
    min_relevance_score: float = _parse_unit_float(
        os.getenv("MIN_RELEVANCE_SCORE", "0.15"), default=0.15
    )

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def is_development(self) -> bool:
        return self.app_env.strip().lower() in {"development", "dev", "local", "test"}


settings = Settings()

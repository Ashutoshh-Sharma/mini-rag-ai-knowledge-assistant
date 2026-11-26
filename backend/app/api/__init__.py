from app.api.chat import router as chat_router
from app.api.documents import router as documents_router
from app.api.health import router as health_router
from app.api.retrieval import router as retrieval_router
from app.api.system import router as system_router

__all__ = [
    "chat_router",
    "documents_router",
    "health_router",
    "retrieval_router",
    "system_router",
]

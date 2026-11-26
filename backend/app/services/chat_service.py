import re
import time

from app.core.config import settings
from app.schemas.chat import (
    ChatQueryResponse,
    Citation,
    RetrievalInfo,
    SourceSnippet,
)
from app.schemas.retrieval import RerankedChunk
from app.services.llm_service import GroqLLMService, get_llm_service
from app.services.retrieval_service import (
    RetrievalService,
    RetrievalValidationError,
    get_retrieval_service,
)
from app.utils.prompt_builder import build_grounded_messages

_SOURCE_REF_RE = re.compile(r"\bSource\s+(\d+)\b", re.IGNORECASE)
_INSUFFICIENT_PHRASES = (
    "do not provide enough information",
    "does not provide enough information",
    "not enough information in the provided",
    "no relevant information was found",
    "cannot answer based on the provided",
)


def _make_snippet(text: str, max_chars: int = 320) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def _build_source_snippets(chunks: list[RerankedChunk]) -> list[SourceSnippet]:
    return [
        SourceSnippet(
            source_number=idx,
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            document_title=chunk.document_title,
            source=chunk.source,
            section=chunk.section,
            chunk_index=chunk.chunk_index,
            similarity_score=chunk.similarity_score,
            mmr_score=chunk.mmr_score,
            relevance_score=chunk.relevance_score,
            snippet=_make_snippet(chunk.text),
        )
        for idx, chunk in enumerate(chunks, start=1)
    ]


def _extract_citations(
    answer: str, chunks: list[RerankedChunk], answered: bool
) -> list[Citation]:
    """Construct citations strictly from retrieved chunk records."""
    if not answered or not chunks:
        return []

    referenced_numbers: list[int] = []
    seen: set[int] = set()
    for match in _SOURCE_REF_RE.findall(answer):
        num = int(match)
        if 1 <= num <= len(chunks) and num not in seen:
            seen.add(num)
            referenced_numbers.append(num)

    target_indices = referenced_numbers if referenced_numbers else list(range(1, len(chunks) + 1))
    citations: list[Citation] = []
    for num in target_indices:
        chunk = chunks[num - 1]
        citations.append(
            Citation(
                source_number=num,
                document_title=chunk.document_title,
                source=chunk.source,
                section=chunk.section,
                chunk_id=chunk.chunk_id,
                relevant_snippet=_make_snippet(chunk.text),
                relevance_score=chunk.relevance_score,
            )
        )
    return citations


class ChatService:
    """Executes the full grounded RAG question-answering pipeline."""

    def __init__(
        self,
        retrieval_service: RetrievalService | None = None,
        llm_service: GroqLLMService | None = None,
        min_relevance_score: float | None = None,
    ) -> None:
        self._retrieval_service = retrieval_service or get_retrieval_service()
        self._llm_service = llm_service or get_llm_service()
        self.min_relevance_score = (
            min_relevance_score
            if min_relevance_score is not None
            else settings.min_relevance_score
        )

    def query(self, question: str, top_k: int | None = None) -> ChatQueryResponse:
        """Retrieve, rerank, and generate a strictly grounded, cited answer."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise RetrievalValidationError("Question is required and cannot be empty.")

        start_time = time.perf_counter()
        retrieval = self._retrieval_service.search(
            question=cleaned_question,
            top_k=top_k,
        )

        retrieval_info = RetrievalInfo(
            top_k=retrieval.top_k,
            final_k=retrieval.final_k,
            mmr_lambda=retrieval.mmr_lambda,
            total_retrieved=retrieval.total_retrieved,
            total_reranked=retrieval.total_reranked,
            retrieval_duration_ms=retrieval.duration_ms,
        )
        source_snippets = _build_source_snippets(retrieval.reranked_chunks)

        top_score = (
            max(c.relevance_score for c in retrieval.reranked_chunks)
            if retrieval.reranked_chunks
            else 0.0
        )

        # No-answer handling: do not call the LLM when no sufficiently relevant context exists.
        if retrieval.total_reranked == 0 or top_score < self.min_relevance_score:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            return ChatQueryResponse(
                question=cleaned_question,
                answer=(
                    "No relevant information was found in the available documents "
                    "to answer this question."
                ),
                answered=False,
                model=None,
                citations=[],
                source_snippets=source_snippets,
                retrieval_info=retrieval_info,
                token_usage=None,
                cost_estimate=None,
                duration_ms=duration_ms,
            )

        messages = build_grounded_messages(
            question=cleaned_question,
            chunks=retrieval.reranked_chunks,
        )
        llm_result = self._llm_service.generate(messages)

        lowered_answer = llm_result.answer.lower()
        has_source_refs = bool(_SOURCE_REF_RE.search(llm_result.answer))
        indicated_insufficient = any(
            phrase in lowered_answer for phrase in _INSUFFICIENT_PHRASES
        )
        answered = not (indicated_insufficient and not has_source_refs)

        citations = _extract_citations(
            answer=llm_result.answer,
            chunks=retrieval.reranked_chunks,
            answered=answered,
        )
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return ChatQueryResponse(
            question=cleaned_question,
            answer=llm_result.answer,
            answered=answered,
            model=llm_result.model,
            citations=citations,
            source_snippets=source_snippets,
            retrieval_info=retrieval_info,
            token_usage=llm_result.token_usage,
            cost_estimate=llm_result.cost_estimate,
            duration_ms=duration_ms,
        )


def get_chat_service() -> ChatService:
    """FastAPI dependency returning the configured ChatService."""
    return ChatService()


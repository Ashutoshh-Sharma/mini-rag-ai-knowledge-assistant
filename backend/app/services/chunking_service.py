import re
import uuid
from dataclasses import dataclass

import tiktoken

from app.core.config import settings
from app.schemas.chunk import DocumentChunk
from app.utils.text_cleaner import clean_text

_PARAGRAPH_BREAK_RE = re.compile(r"\n{2,}")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_MARKDOWN_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+([A-Z][^\n]{1,80})$")
_COLON_HEADING_RE = re.compile(r"^([A-Z][^.!?;]{1,60}):$")
_UPPERCASE_HEADING_RE = re.compile(r"^[A-Z0-9][A-Z0-9\s\-:&/]{2,78}$")


@dataclass(frozen=True)
class _TextSpan:
    start: int
    end: int
    section: str


class ChunkingService:
    """Token-aware document chunker that preserves structure and section metadata."""

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        encoding_name: str | None = None,
    ) -> None:
        self.chunk_size = (
            chunk_size if chunk_size is not None else settings.chunk_size_tokens
        )
        self.chunk_overlap = (
            chunk_overlap
            if chunk_overlap is not None
            else settings.chunk_overlap_tokens
        )
        self.encoding_name = encoding_name or settings.tokenizer_encoding

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than 0.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

        self._encoder = self._load_encoder(self.encoding_name)

    @staticmethod
    def _load_encoder(encoding_name: str) -> tiktoken.Encoding:
        return tiktoken.get_encoding(encoding_name)

    def count_tokens(self, text: str) -> int:
        """Count tokens using the configured embedding-compatible tokenizer."""
        if not text:
            return 0
        return len(self._encoder.encode(text))

    @staticmethod
    def _detect_heading(line: str) -> str | None:
        stripped = line.strip()
        if not stripped:
            return None

        md_match = _MARKDOWN_HEADING_RE.match(stripped)
        if md_match:
            return md_match.group(1).strip()

        if len(stripped) > 80 or len(stripped.split()) > 10:
            return None

        numbered_match = _NUMBERED_HEADING_RE.match(stripped)
        if numbered_match and not stripped.endswith("."):
            return stripped

        colon_match = _COLON_HEADING_RE.match(stripped)
        if colon_match:
            return colon_match.group(1).strip()

        if _UPPERCASE_HEADING_RE.match(stripped) and any(
            ch.isalpha() for ch in stripped
        ):
            return stripped

        return None

    def _extract_paragraph_spans(
        self, cleaned_text: str, default_section: str = "General"
    ) -> list[_TextSpan]:
        """Split cleaned text into paragraph spans annotated with section headings."""
        raw_blocks: list[tuple[int, int]] = []
        cursor = 0
        for match in _PARAGRAPH_BREAK_RE.finditer(cleaned_text):
            if match.start() > cursor:
                raw_blocks.append((cursor, match.start()))
            cursor = match.end()
        if cursor < len(cleaned_text):
            raw_blocks.append((cursor, len(cleaned_text)))

        spans: list[_TextSpan] = []
        current_section = default_section
        pending_heading_start: int | None = None

        for b_start, b_end in raw_blocks:
            block_text = cleaned_text[b_start:b_end]
            lines = block_text.split("\n")
            first_line_heading = self._detect_heading(lines[0])

            if len(lines) == 1 and first_line_heading:
                current_section = first_line_heading
                if pending_heading_start is None:
                    pending_heading_start = b_start
                continue

            if first_line_heading:
                current_section = first_line_heading

            effective_start = (
                pending_heading_start if pending_heading_start is not None else b_start
            )
            pending_heading_start = None
            spans.append(
                _TextSpan(start=effective_start, end=b_end, section=current_section)
            )

        # If the document ended with a standalone heading, emit it as its own span.
        if pending_heading_start is not None:
            spans.append(
                _TextSpan(
                    start=pending_heading_start,
                    end=len(cleaned_text),
                    section=current_section,
                )
            )

        return spans

    def _split_span_by_tokens(
        self, cleaned_text: str, start: int, end: int, section: str
    ) -> list[_TextSpan]:
        """Split an oversized text span into <= chunk_size segments at word/char bounds."""
        segments: list[_TextSpan] = []
        pos = start

        while pos < end:
            while pos < end and cleaned_text[pos].isspace():
                pos += 1
            if pos >= end:
                break

            if self.count_tokens(cleaned_text[pos:end]) <= self.chunk_size:
                segments.append(_TextSpan(start=pos, end=end, section=section))
                break

            low = pos + 1
            high = end
            best = pos + 1
            while low <= high:
                mid = (low + high) // 2
                if self.count_tokens(cleaned_text[pos:mid]) <= self.chunk_size:
                    best = mid
                    low = mid + 1
                else:
                    high = mid - 1

            # Prefer breaking at whitespace so words are not split mid-token.
            if best < end and not cleaned_text[best].isspace():
                ws_pos = cleaned_text.rfind(" ", pos + 1, best)
                nl_pos = cleaned_text.rfind("\n", pos + 1, best)
                split_at = max(ws_pos, nl_pos)
                if split_at > pos:
                    best = split_at

            seg_end = best
            while seg_end > pos and cleaned_text[seg_end - 1].isspace():
                seg_end -= 1
            if seg_end <= pos:
                seg_end = best

            segments.append(_TextSpan(start=pos, end=seg_end, section=section))
            pos = best

        return segments

    def _split_into_sentence_spans(
        self, cleaned_text: str, span: _TextSpan
    ) -> list[_TextSpan]:
        """Split a paragraph span into sentence-level spans (falling back to tokens)."""
        sub_text = cleaned_text[span.start : span.end]
        raw_sentences: list[tuple[int, int]] = []
        cursor = 0
        for match in _SENTENCE_BREAK_RE.finditer(sub_text):
            if match.start() > cursor:
                raw_sentences.append((span.start + cursor, span.start + match.start()))
            cursor = match.end()
        if cursor < len(sub_text):
            raw_sentences.append((span.start + cursor, span.end))

        units: list[_TextSpan] = []
        for s_start, s_end in raw_sentences:
            while s_start < s_end and cleaned_text[s_start].isspace():
                s_start += 1
            while s_end > s_start and cleaned_text[s_end - 1].isspace():
                s_end -= 1
            if s_start >= s_end:
                continue

            if self.count_tokens(cleaned_text[s_start:s_end]) <= self.chunk_size:
                units.append(_TextSpan(start=s_start, end=s_end, section=span.section))
            else:
                units.extend(
                    self._split_span_by_tokens(
                        cleaned_text, s_start, s_end, span.section
                    )
                )

        return units

    def _build_atomic_units(
        self, cleaned_text: str, paragraph_spans: list[_TextSpan]
    ) -> list[_TextSpan]:
        """Keep paragraphs intact when they fit; split oversized paragraphs cleanly."""
        units: list[_TextSpan] = []
        for span in paragraph_spans:
            if self.count_tokens(cleaned_text[span.start : span.end]) <= self.chunk_size:
                units.append(span)
            else:
                units.extend(self._split_into_sentence_spans(cleaned_text, span))
        return units

    def _find_overlap_start(
        self, cleaned_text: str, chunk_start: int, chunk_end: int
    ) -> int | None:
        """Find a clean sentence/word boundary ~chunk_overlap tokens before chunk_end."""
        if self.chunk_overlap <= 0:
            return None

        chunk_text = cleaned_text[chunk_start:chunk_end]
        if self.count_tokens(chunk_text) <= self.chunk_overlap:
            return None

        # Collect sentence start candidates strictly inside (chunk_start, chunk_end).
        candidates: list[int] = []
        for match in _SENTENCE_BREAK_RE.finditer(chunk_text):
            cand = chunk_start + match.end()
            while cand < chunk_end and cleaned_text[cand].isspace():
                cand += 1
            if chunk_start < cand < chunk_end:
                candidates.append(cand)

        max_overlap = min(
            max(self.chunk_overlap + 30, int(self.chunk_overlap * 1.25)),
            self.chunk_size - 1,
        )
        best_cand: int | None = None
        best_diff = float("inf")

        for cand in candidates:
            toks = self.count_tokens(cleaned_text[cand:chunk_end])
            if 1 <= toks <= max_overlap:
                diff = abs(toks - self.chunk_overlap)
                if diff < best_diff:
                    best_diff = diff
                    best_cand = cand

        if best_cand is not None:
            return best_cand

        # Fallback: binary search near chunk_overlap tokens and snap to whitespace.
        low = chunk_start + 1
        high = chunk_end - 1
        approx = chunk_end - 1
        while low <= high:
            mid = (low + high) // 2
            toks = self.count_tokens(cleaned_text[mid:chunk_end])
            if toks <= self.chunk_overlap:
                approx = mid
                high = mid - 1
            else:
                low = mid + 1

        ws_pos = cleaned_text.find(" ", approx, chunk_end)
        if ws_pos != -1 and ws_pos + 1 < chunk_end:
            return ws_pos + 1
        if chunk_start < approx < chunk_end:
            return approx
        return None

    def chunk_text(
        self,
        raw_text: str,
        document_id: str,
        document_title: str,
        source: str,
    ) -> list[DocumentChunk]:
        """Clean text and split it into token-aware chunks with rich metadata."""
        cleaned_text = clean_text(raw_text)
        if not cleaned_text:
            return []

        paragraph_spans = self._extract_paragraph_spans(cleaned_text)
        units = self._build_atomic_units(cleaned_text, paragraph_spans)
        if not units:
            return []

        chunks: list[DocumentChunk] = []
        soft_section_break_tokens = int(self.chunk_size * 0.65)
        unit_idx = 0
        overlap_start_pos: int | None = None

        while unit_idx < len(units):
            first_unit = units[unit_idx]
            chunk_start = (
                overlap_start_pos
                if overlap_start_pos is not None
                and overlap_start_pos < first_unit.start
                else first_unit.start
            )
            chunk_section = first_unit.section

            # Ensure the first unit fits with the overlap prefix; drop overlap if needed.
            if (
                overlap_start_pos is not None
                and self.count_tokens(cleaned_text[chunk_start : first_unit.end])
                > self.chunk_size
            ):
                chunk_start = first_unit.start

            chunk_end = first_unit.end
            end_unit_idx = unit_idx
            spanned_sections: list[str] = [chunk_section]

            def _record_section(sec: str) -> None:
                if sec and sec not in spanned_sections:
                    spanned_sections.append(sec)

            next_idx = unit_idx + 1
            while next_idx < len(units):
                candidate = units[next_idx]
                current_tokens = self.count_tokens(cleaned_text[chunk_start:chunk_end])
                if (
                    candidate.section != spanned_sections[-1]
                    and current_tokens >= soft_section_break_tokens
                ):
                    break

                combined_tokens = self.count_tokens(
                    cleaned_text[chunk_start : candidate.end]
                )
                if combined_tokens <= self.chunk_size:
                    chunk_end = candidate.end
                    _record_section(candidate.section)
                    end_unit_idx = next_idx
                    next_idx += 1
                else:
                    # If stopping at paragraph boundary leaves a small chunk, try sentences
                    # from the next paragraph so chunks stay well-packed without waste.
                    if current_tokens < soft_section_break_tokens:
                        sub_sentences = self._split_into_sentence_spans(
                            cleaned_text, candidate
                        )
                        added_sub = False
                        for sub in sub_sentences:
                            if (
                                self.count_tokens(cleaned_text[chunk_start : sub.end])
                                <= self.chunk_size
                            ):
                                chunk_end = sub.end
                                _record_section(candidate.section)
                                added_sub = True
                            else:
                                break
                        if added_sub and chunk_end < candidate.end:
                            # Replace remaining tail of candidate so next pass continues cleanly.
                            tail_start = chunk_end
                            while (
                                tail_start < candidate.end
                                and cleaned_text[tail_start].isspace()
                            ):
                                tail_start += 1
                            if tail_start < candidate.end:
                                units[next_idx] = _TextSpan(
                                    start=tail_start,
                                    end=candidate.end,
                                    section=candidate.section,
                                )
                            else:
                                end_unit_idx = next_idx
                    break

            chunk_text = cleaned_text[chunk_start:chunk_end]
            token_count = self.count_tokens(chunk_text)
            chunks.append(
                DocumentChunk(
                    chunk_id=str(uuid.uuid4()),
                    document_id=document_id,
                    document_title=document_title,
                    source=source,
                    section=" / ".join(spanned_sections),
                    chunk_index=len(chunks),
                    start_position=chunk_start,
                    end_position=chunk_end,
                    token_count=token_count,
                    text=chunk_text,
                )
            )

            next_unit_idx = end_unit_idx + 1
            if next_unit_idx >= len(units):
                break

            # Advance unit_idx to the first unit starting at or after chunk_end.
            while next_unit_idx < len(units) and units[next_unit_idx].end <= chunk_end:
                next_unit_idx += 1
            if next_unit_idx >= len(units):
                break

            overlap_start_pos = self._find_overlap_start(
                cleaned_text, chunk_start, chunk_end
            )
            unit_idx = next_unit_idx

        return chunks


def get_chunking_service() -> ChunkingService:
    """Return the configured ChunkingService instance."""
    return ChunkingService()

import re


_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200d\ufeff]")
_INLINE_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_HEADING_PREFIX_RE = re.compile(r"^\s*#{1,6}\s+")


def clean_text(text: str | None) -> str:
    """Normalize whitespace while preserving paragraphs, headings, and lists."""
    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.replace("\u00a0", " ")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        stripped_right = raw_line.rstrip()
        if not stripped_right.strip():
            cleaned_lines.append("")
            continue

        # Preserve single-level list/heading line readability while collapsing extra spaces.
        if _LIST_PREFIX_RE.match(stripped_right) or _HEADING_PREFIX_RE.match(stripped_right):
            leading_len = len(stripped_right) - len(stripped_right.lstrip(" "))
            indent = " " * min(leading_len, 4)
            body = _INLINE_WHITESPACE_RE.sub(" ", stripped_right.lstrip())
            cleaned_lines.append(f"{indent}{body}")
        else:
            cleaned_lines.append(_INLINE_WHITESPACE_RE.sub(" ", stripped_right.strip()))

    joined = "\n".join(cleaned_lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()


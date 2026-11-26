import io
from pathlib import Path
from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFExtractionError(ValueError):
    """Raised when a PDF file cannot be read or contains no extractable text."""


def sanitize_filename(filename: str | None) -> str:
    """Return a safe filename stripped of any directory traversal components."""
    if not filename:
        return ""
    normalized = filename.replace("\\", "/").strip()
    return Path(normalized).name


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """Validate and extract readable text from PDF bytes."""
    if not pdf_bytes:
        raise PDFExtractionError("Uploaded PDF file is empty.")

    if not pdf_bytes.lstrip().startswith(b"%PDF-"):
        raise PDFExtractionError("Uploaded file is not a valid PDF document.")

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
    except (PdfReadError, Exception) as exc:
        raise PDFExtractionError(
            "Unable to read PDF file. It may be corrupted or malformed."
        ) from exc

    if reader.is_encrypted:
        raise PDFExtractionError(
            "Password-protected or encrypted PDF files are not supported."
        )

    if len(reader.pages) == 0:
        raise PDFExtractionError("The PDF document contains no pages.")

    extracted_pages: list[str] = []
    try:
        for page in reader.pages:
            page_text = (page.extract_text() or "").strip()
            if page_text:
                extracted_pages.append(page_text)
    except (PdfReadError, Exception) as exc:
        raise PDFExtractionError(
            "Unable to extract text from one or more PDF pages."
        ) from exc

    full_text = "\n\n".join(extracted_pages).strip()
    if not full_text:
        raise PDFExtractionError(
            "No readable text found in the PDF. Scanned image-only or blank PDFs are not supported yet."
        )

    return full_text


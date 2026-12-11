"""PDF text extraction and normalized bounding-box capture using PyMuPDF."""

import re
from dataclasses import dataclass, field

import pymupdf

from app.core.exceptions import BadRequestError


@dataclass(frozen=True)
class NormalizedBBox:
    """Normalized [0, 1] bounding box on a PDF page."""

    x0: float
    y0: float
    x1: float
    y1: float

    def to_dict(self) -> dict[str, float]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1}


@dataclass(frozen=True)
class TextBlock:
    """Extracted text block with normalized page coordinates."""

    text: str
    bbox: NormalizedBBox


@dataclass(frozen=True)
class ExtractedPage:
    """Cleaned text and spatial blocks extracted from a single PDF page."""

    page_number: int
    text: str
    blocks: list[TextBlock] = field(default_factory=list)


@dataclass(frozen=True)
class ExtractedDocument:
    """Page-level extracted content and document metadata."""

    pages: list[ExtractedPage]
    metadata: dict[str, str] = field(default_factory=dict)
    total_pages: int = 0


def clean_text(raw_text: str) -> str:
    """Normalize whitespace and line breaks while preserving paragraph boundaries."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_page_blocks(page: pymupdf.Page) -> list[TextBlock]:
    """Extract normalized bounding boxes for text blocks on a PyMuPDF page."""
    width = float(page.rect.width) or 1.0
    height = float(page.rect.height) or 1.0
    blocks: list[TextBlock] = []

    for raw in page.get_text("blocks"):
        if len(raw) < 7 or int(raw[6]) != 0:
            continue
        cleaned = clean_text(str(raw[4]))
        if not cleaned:
            continue
        bbox = NormalizedBBox(
            x0=round(max(0.0, min(1.0, float(raw[0]) / width)), 4),
            y0=round(max(0.0, min(1.0, float(raw[1]) / height)), 4),
            x1=round(max(0.0, min(1.0, float(raw[2]) / width)), 4),
            y1=round(max(0.0, min(1.0, float(raw[3]) / height)), 4),
        )
        blocks.append(TextBlock(text=cleaned, bbox=bbox))
    return blocks


def extract_pdf(file_bytes: bytes) -> ExtractedDocument:
    """Extract cleaned page-by-page text and bounding boxes from PDF bytes."""
    if not file_bytes:
        raise BadRequestError("Uploaded PDF file is empty.")

    try:
        pdf = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise BadRequestError("Uploaded file is not a valid or readable PDF.") from exc

    try:
        total_pages = len(pdf)
        if total_pages == 0:
            raise BadRequestError("Uploaded PDF contains zero pages.")

        metadata = {k: str(v) for k, v in (pdf.metadata or {}).items() if v is not None and str(v).strip()}

        pages: list[ExtractedPage] = []
        for idx in range(total_pages):
            page = pdf[idx]
            cleaned = clean_text(page.get_text("text"))
            if cleaned:
                blocks = _extract_page_blocks(page)
                pages.append(ExtractedPage(page_number=idx + 1, text=cleaned, blocks=blocks))

        return ExtractedDocument(pages=pages, metadata=metadata, total_pages=total_pages)
    finally:
        pdf.close()

import logging
import re

import pdfplumber
from pathlib import Path
from pydantic import BaseModel

from .ocr import extract_text_with_ocr, extract_page_with_ocr

logging.getLogger("pdfminer").setLevel(logging.ERROR)


MIN_TEXT_THRESHOLD = 100
MIN_PAGE_TEXT_THRESHOLD = 40


class PageText(BaseModel):
    page_number: int
    text: str
    used_ocr: bool = False


def compact_page_text(text: str) -> str:
    """Collapse layout-mode whitespace padding.

    Runs of 3+ spaces/tabs become two spaces; blank-only lines are dropped.
    """
    lines = []
    for line in text.splitlines():
        compacted = re.sub(r"[ \t]{3,}", "  ", line).strip()
        if compacted:
            lines.append(compacted)
    return "\n".join(lines)


def is_garbled_text(text: str) -> bool:
    """Detect broken-ToUnicode-CMap output: (cid:...) soup or near-zero spaces."""
    if text.count("(cid:") >= 10:
        return True
    return len(text) > 200 and (text.count(" ") / len(text)) < 0.03


def extract_pages_from_pdf(pdf_path: Path) -> list[PageText]:
    """Extract text page-by-page with per-page OCR fallback."""
    pages: list[PageText] = []

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text(layout=True)
                except Exception:
                    page_text = page.extract_text()

                page_text = page_text or ""
                used_ocr = False

                if (len(page_text.strip()) < MIN_PAGE_TEXT_THRESHOLD
                        or is_garbled_text(page_text)):
                    ocr_text = extract_page_with_ocr(pdf_path, i)
                    if is_garbled_text(page_text):
                        if ocr_text.strip():
                            page_text = ocr_text
                            used_ocr = True
                    elif len(ocr_text.strip()) > len(page_text.strip()):
                        page_text = ocr_text
                        used_ocr = True

                pages.append(
                    PageText(
                        page_number=i,
                        text=compact_page_text(page_text),
                        used_ocr=used_ocr,
                    )
                )

    except Exception as e:
        print(f"  → pdfplumber failed: {e}, trying full-document OCR")
        text = extract_text_with_ocr(pdf_path)
        if text.strip():
            pages.append(
                PageText(page_number=1, text=compact_page_text(text), used_ocr=True)
            )

    return pages


def extract_text_from_pdf(pdf_path: Path) -> str:
    """
    Extract text from PDF. Try pdfplumber first, fall back to OCR if insufficient text.
    """
    pages = extract_pages_from_pdf(pdf_path)
    return "\n".join(p.text for p in pages)

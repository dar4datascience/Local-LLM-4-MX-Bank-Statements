import pytesseract
from pytesseract import TesseractError
from pdf2image import convert_from_path
from pathlib import Path

_spa_fallback_notified = False


def _ocr_image(image) -> str:
    """OCR one image in Spanish, falling back to English if spa is missing."""
    global _spa_fallback_notified
    try:
        return pytesseract.image_to_string(image, lang="spa")
    except TesseractError as e:
        if "spa" in str(e):
            if not _spa_fallback_notified:
                print("  → spa.traineddata missing; falling back to eng OCR")
                _spa_fallback_notified = True
            return pytesseract.image_to_string(image, lang="eng")
        raise


def extract_page_with_ocr(pdf_path: Path, page_number: int) -> str:
    """OCR a single page of a PDF using Tesseract (Spanish)."""
    try:
        images = convert_from_path(
            pdf_path, first_page=page_number, last_page=page_number
        )
        if not images:
            return ""
        return _ocr_image(images[0])
    except Exception as e:
        print(f"  → OCR failed on page {page_number}: {e}")
        return ""


def extract_text_with_ocr(pdf_path: Path) -> str:
    """
    Extract text from image-based PDF using Tesseract OCR.
    """
    try:
        images = convert_from_path(pdf_path)
        text_parts = []

        for i, image in enumerate(images):
            print(f"    OCR page {i+1}/{len(images)}")
            page_text = _ocr_image(image)
            text_parts.append(page_text)

        return "\n".join(text_parts)

    except Exception as e:
        print(f"  → OCR failed: {e}")
        return ""

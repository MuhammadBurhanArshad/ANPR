"""Character recognition (OCR) module for number plates."""

from dataclasses import dataclass
import re
from typing import Optional

import numpy as np

_EASYOCR_READER = None
_ALPHANUMERIC_RE = re.compile(r"[^A-Z0-9-]")


@dataclass
class OCRResult:
    """Recognized plate text and confidence score."""

    text: str
    confidence: float
    engine: str


def clean_plate_text(raw_text: str) -> str:
    """Normalize OCR output to uppercase alphanumeric characters and hyphens."""
    cleaned = _ALPHANUMERIC_RE.sub("", raw_text.upper().strip())
    return cleaned


def _get_easyocr_reader():
    global _EASYOCR_READER
    if _EASYOCR_READER is None:
        import easyocr

        _EASYOCR_READER = easyocr.Reader(["en"], gpu=False, verbose=False)
    return _EASYOCR_READER


def read_plate_text(plate_image: np.ndarray) -> OCRResult:
    """Extract number plate characters using EasyOCR, falling back to Tesseract."""
    try:
        reader = _get_easyocr_reader()
        results = reader.readtext(
            plate_image,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
        )
        if results:
            parts = []
            confidences = []
            for _, text, conf in results:
                cleaned = clean_plate_text(text)
                if cleaned:
                    parts.append(cleaned)
                    confidences.append(float(conf))
            if parts:
                avg_conf = sum(confidences) / len(confidences)
                return OCRResult(
                    text=" ".join(parts),
                    confidence=round(avg_conf, 4),
                    engine="easyocr",
                )
    except ImportError:
        pass

    try:
        import pytesseract

        try:
            config = "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
            raw = pytesseract.image_to_string(plate_image, config=config)
            cleaned = clean_plate_text(raw)
            return OCRResult(
                text=cleaned or "UNREADABLE",
                confidence=0.0 if not cleaned else 0.75,
                engine="pytesseract",
            )
        except (pytesseract.TesseractNotFoundError, OSError):
            return OCRResult(text="OCR_UNAVAILABLE", confidence=0.0, engine="none")
    except ImportError:
        return OCRResult(text="OCR_UNAVAILABLE", confidence=0.0, engine="none")

    return OCRResult(text="UNREADABLE", confidence=0.0, engine="easyocr")

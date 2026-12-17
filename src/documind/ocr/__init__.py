"""OCR engines, abstractions, and language resolution utilities."""

from __future__ import annotations

from .engine import installed_langs, resolve_lang, run_ocr
from .interfaces import CropTextRecognizer, NBestCropRecognizer

__all__ = [
    "CropTextRecognizer",
    "NBestCropRecognizer",
    "installed_langs",
    "resolve_lang",
    "run_ocr",
]

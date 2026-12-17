"""OCR with Tesseract. Returns words with boxes in ORIGINAL-image coordinates."""

from __future__ import annotations

import warnings

import numpy as np
import pytesseract
from pytesseract import Output

from ..config import OCR_LANG, OCR_PSM, OCR_TEXT_PX, OCR_UPSCALE, TESSERACT_CMD

if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

_INSTALLED: set[str] | None = None
_WARNED: set[str] = set()


def installed_langs() -> set[str]:
    """Tesseract language packs found on this machine (cached). Empty set if they cannot be listed."""
    global _INSTALLED
    if _INSTALLED is None:
        try:
            _INSTALLED = set(pytesseract.get_languages(config=""))
        except Exception:
            _INSTALLED = set()
    return _INSTALLED


def resolve_lang(lang: str | None = None) -> str:
    """Language string for Tesseract ("eng+fra"), keeping only the packs that are installed.

    A language that is not installed makes Tesseract fail on the WHOLE page, so the document came back empty (text "ignored").
    Here the missing pack is dropped with one warning, and the page is still read with the others ("eng" as the last resort).
    """
    wanted = [x for x in (lang or OCR_LANG).split("+") if x]
    have = installed_langs()
    if not have:  # cannot list them: let Tesseract decide
        return "+".join(wanted) or "eng"
    ok = [x for x in wanted if x in have]
    for x in wanted:
        if x not in have and x not in _WARNED:
            _WARNED.add(x)
            warnings.warn(
                f"Tesseract language '{x}' is not installed: skipped. Install {x}.traineddata to read that language.",
                stacklevel=2,
            )
    return "+".join(ok) or ("eng" if "eng" in have else sorted(have - {"osd"})[0] if have - {"osd"} else "eng")


def run_ocr(
    gray: np.ndarray,
    *,
    scale: float = 1.0,
    lang: str = OCR_LANG,
    psm: int = OCR_PSM,
    handwriting: bool = False,
    upscale: bool | None = None,
) -> list[dict]:
    """`upscale`: enlarge small text before Tesseract (None = the OCR_UPSCALE setting). Every document type reads through here, so a small
    image or a small crop is enlarged in ONE place; the boxes are mapped back, the caller sees the same coordinates as before.
    """
    f, work = 1.0, gray
    if OCR_UPSCALE if upscale is None else upscale:
        from ..preprocessing.image import upscale_for_ocr

        work, f = upscale_for_ocr(gray, target=OCR_TEXT_PX)
    data = pytesseract.image_to_data(
        work, lang=resolve_lang(lang), config=f"--oem 3 --psm {psm}", output_type=Output.DICT
    )
    words: list[dict] = []
    for i, text in enumerate(data["text"]):
        text = (text or "").strip()
        if not text:
            continue
        conf = float(data["conf"][i])
        if conf < 0:  # Tesseract uses -1 for non-word boxes
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(
            {
                "text": text,
                "conf": conf,
                "x0": x / (scale * f),
                "y0": y / (scale * f),
                "x1": (x + w) / (scale * f),
                "y1": (y + h) / (scale * f),
            }
        )
    from .refine import (
        refine_words,
    )  # optional second opinion of the trained model (DOCUMIND_OCR_REFINE, off by default)

    words = refine_words(gray, words, scale)
    if handwriting:  # full-page reading of a document that may contain handwriting (never for the training corpus)
        from .handwriting import rescue

        words = rescue(gray, words, scale, lang)
    return words

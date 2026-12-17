"""A second OCR for SMALL text: RapidOCR (the PaddleOCR detection + recognition models, run locally with onnxruntime, no network, no GPU).

Why: Tesseract cannot read letters of 4-6 px (a 376 x 531 px invoice): it returns noise ("Wrericow ite Pwo Oriine") whatever the enlargement,
the detail is not in the pixels for its character model. The PaddleOCR models are trained on small, low-resolution text and read the same page:
"Invoice #: 123", "Bill to", "Bank account: 123456789012", the dates, the prices, "Total US$633.36". A digit may still be wrong ("123.00" read 123.99):
the arithmetic of the invoice restores those (postprocess._repair_rows).

It is optional.  pip install rapidocr-onnxruntime       (about 20 MB, the models are inside the package)
Without it nothing changes: Tesseract reads, as before.  OCR_SMALL_ENGINE=off turns it off; OCR_SMALL_PX (default 6.5) is the letter height under which it takes over.

The words come back in the same form as run_ocr: {"text", "conf" (0-100), "x0", "y0", "x1", "y1"} in the pixels of the image given, divided by `scale`.
RapidOCR reads best at the size of the picture, NOT enlarged (x1 > x2 > x3 on the 376 px invoice): it is given the original page.
"""

from __future__ import annotations

import os

import numpy as np

SMALL_PX = float(
    os.getenv("OCR_SMALL_PX", "6.5")
)  # letters shorter than this: Tesseract is not reliable, RapidOCR takes over
EXTRA_PX = float(
    os.getenv("OCR_SMALL_EXTRA_PX", "9.0")
)  # shorter than this: RapidOCR is one more reading for the rules
_ENGINE = None
_FAILED = False


def mode() -> str:
    """OCR_ENGINE: which engine reads the PAGE.
        auto       (default) Tesseract reads; RapidOCR takes over (or adds a reading) only when the letters are tiny
        rapid      RapidOCR reads every page; Tesseract only when RapidOCR is not installed, fails, or finds too few words (and for the orientation of a page)
        tesseract  Tesseract only, RapidOCR never
    The fields (boxes) are read by DOCUMIND_OCR (documind.inference.receipts.ocr_box): `trocr` = your trained model alone, no Tesseract.
    """
    m = os.getenv("OCR_ENGINE", "auto").strip().lower()
    return m if m in ("auto", "rapid", "tesseract") else "auto"


def enabled() -> bool:
    return mode() != "tesseract" and os.getenv("OCR_SMALL_ENGINE", "auto").lower() not in (
        "off",
        "0",
        "false",
        "no",
        "tesseract",
    )


def page_text(words: list[dict]) -> str:
    """The words of a page as lines of text (top to bottom, left to right): what the router needs to look for key words."""
    if not words:
        return ""
    hs = sorted(max(1.0, w["y1"] - w["y0"]) for w in words)
    tol = 0.6 * hs[len(hs) // 2]
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda w: (w["y0"] + w["y1"]) / 2):
        cy = (w["y0"] + w["y1"]) / 2
        if lines and abs(cy - sum((x["y0"] + x["y1"]) / 2 for x in lines[-1]) / len(lines[-1])) <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return "\n".join(" ".join(w["text"] for w in sorted(ln, key=lambda w: w["x0"])) for ln in lines)


def available() -> bool:
    """True when RapidOCR is installed and loads (the engine is built once, a failure is remembered)."""
    return _engine() is not None


def _engine():
    global _ENGINE, _FAILED
    if _ENGINE is None and not _FAILED:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _ENGINE = RapidOCR()
        except Exception:  # not installed, or onnxruntime cannot load: Tesseract only
            _FAILED = True
    return _ENGINE


def _words_of_line(item: list, scale: float) -> list[dict]:
    """One recognised line -> words. The characters of the line have their own boxes: a word is the characters between two spaces."""
    box, text, conf = item[0], str(item[1]), float(item[2])
    xs, ys = [p[0] for p in box], [p[1] for p in box]
    chars = item[4] if len(item) > 5 and item[4] else None
    cboxes = item[3] if len(item) > 5 and item[3] else None
    cconf = item[5] if len(item) > 5 and item[5] else None
    out: list[dict] = []
    if chars and cboxes and len(chars) == len(cboxes):
        cur: list[int] = []
        for i, ch in enumerate(list(chars) + [" "]):
            if ch != " " and i < len(chars):
                cur.append(i)
                continue
            if cur:
                bx = [cboxes[j] for j in cur]
                px, py = [p[0] for b in bx for p in b], [p[1] for b in bx for p in b]
                cf = float(np.mean([cconf[j] for j in cur])) if cconf else conf
                out.append(
                    {
                        "text": "".join(chars[j] for j in cur),
                        "conf": 100.0 * cf,
                        "x0": min(px) / scale,
                        "y0": min(py) / scale,
                        "x1": max(px) / scale,
                        "y1": max(py) / scale,
                    }
                )
                cur = []
        return out
    parts = text.split()  # no character boxes: the words share the width of the line in proportion to their length
    total = max(1, sum(len(p) for p in parts) + len(parts) - 1)
    x = min(xs)
    for p in parts:
        w = (max(xs) - min(xs)) * len(p) / total
        out.append(
            {
                "text": p,
                "conf": 100.0 * conf,
                "x0": x / scale,
                "y0": min(ys) / scale,
                "x1": (x + w) / scale,
                "y1": max(ys) / scale,
            }
        )
        x += (max(xs) - min(xs)) * (len(p) + 1) / total
    return out


def _clean(text: str) -> str:
    """The dollar sign of a tiny "US$633.36" is read as a letter S."""
    import re

    return re.sub(r"^US[S5](?=\d)", "US$", text)


def run_rapid(img: np.ndarray, *, scale: float = 1.0, min_conf: float = 0.30) -> list[dict]:
    """Read `img` (grey or BGR, as it is) with RapidOCR -> words like run_ocr. [] when RapidOCR is not available or finds nothing."""
    eng = _engine()
    if eng is None or img is None or img.size == 0:
        return []
    bgr = img if img.ndim == 3 else np.stack([img] * 3, axis=-1)
    try:
        res, _ = eng(np.ascontiguousarray(bgr), return_word_box=True)
    except Exception:
        return []
    words: list[dict] = []
    for item in res or []:
        if float(item[2]) < min_conf:
            continue
        words += [
            {**w, "text": _clean(w["text"])} for w in _words_of_line(item, scale) if w["conf"] >= 100.0 * min_conf
        ]
    return sorted(words, key=lambda w: ((w["y0"] + w["y1"]) / 2, w["x0"]))


def text_height(img: np.ndarray) -> float | None:
    """Height in pixels of the letters of the page (see preprocessing.image.estimate_text_height). None: not enough text to tell."""
    from ..preprocessing.image import estimate_text_height

    return estimate_text_height(img)


def wanted(img: np.ndarray) -> tuple[bool, bool]:
    """-> (use it as THE reading, use it as one more reading). Both False when it is off, not installed, or the text is big enough for Tesseract."""
    if not enabled() or not available():
        return False, False
    if mode() == "rapid":  # OCR_ENGINE=rapid: it is THE reading of every page, whatever the size of the letters
        return True, True
    th = text_height(img)
    if th is None:
        return False, False
    return th < SMALL_PX, th < EXTRA_PX


# --------------------------------------------------------------------------- several readings -> one
def _overlap(a: dict, b: dict) -> float:
    """How much two word boxes cover each other (intersection / the smaller box); 0 when they do not touch."""
    ix = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    iy = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    if ix <= 0 or iy <= 0:
        return 0.0
    return (
        ix * iy / max(1e-6, min((a["x1"] - a["x0"]) * (a["y1"] - a["y0"]), (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])))
    )


def _plain(t: str) -> str:
    return "".join(c for c in t.lower() if c.isalnum())


def fuse(readings: list[list[dict]], *, min_single_conf: float = 80.0) -> list[dict]:
    """One reading from several readings of the same small page (the same picture read at different sizes: each size makes other mistakes).
    The words of the first reading are the frame. A word of another reading that covers one of them votes for its text; a word that covers none
    is a word the first reading missed (a one-digit quantity): it is added when two readings agree on it, or when it is read with a high confidence.
    For each word the text most readings agree on wins, then the more confident one."""
    readings = [r for r in readings if r]
    if not readings:
        return []
    frame = [dict(w) for w in readings[0]]
    groups: list[list[dict]] = [[w] for w in frame]
    extra: list[list[dict]] = []
    for r in readings[1:]:
        for w in r:
            best, bo = None, 0.0
            for g in groups + extra:
                o = _overlap(g[0], w)
                if o > bo:
                    best, bo = g, o
            if best is not None and bo >= 0.45:
                best.append(w)
            else:
                extra.append([w])
    out: list[dict] = []
    for g in groups + [g for g in extra if len(g) >= 2 or g[0]["conf"] >= min_single_conf]:
        votes: dict[str, list[dict]] = {}
        for w in g:
            votes.setdefault(_plain(w["text"]) or w["text"], []).append(w)
        top = max(votes.values(), key=lambda ws: (len(ws), max(w["conf"] for w in ws)))
        w = dict(max(top, key=lambda w: w["conf"]))
        w["conf"] = float(np.mean([x["conf"] for x in top]))
        w["votes"] = f"{len(top)}/{len(g)}"
        out.append(w)
    return sorted(out, key=lambda w: ((w["y0"] + w["y1"]) / 2, w["x0"]))

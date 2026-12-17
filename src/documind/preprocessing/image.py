"""Image pre-processing steps (the "pretreatment" stage).

Pipeline (each step can be switched off):
  1. grayscale
  2. deskew (projection-profile search, +-10 degrees)
  3. resize so that the long side is ~2400 px (Tesseract works best around 300 dpi)
  4. shadow / uneven-lighting removal
  5. light denoising + CLAHE contrast
  6. optional adaptive binarisation

`Prepared.scale` is the resize factor, so OCR boxes can be mapped back to the
coordinates of the ORIGINAL image (needed to align OCR words with FATURA labels).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

TARGET_LONG_SIDE = 2400
MIN_LONG_SIDE = 1600
MAX_LONG_SIDE = 3600
TARGET_TEXT_PX = 24  # height of a capital letter that Tesseract reads well
MAX_UPSCALE = 6.0  # never enlarge more than this (a smaller image than that has no text to find anyway)
MAX_PIXELS = 40_000_000  # ... nor beyond this many pixels (memory)


@dataclass
class Prepared:
    image: np.ndarray  # grayscale uint8 image given to the OCR
    scale: float  # processed size / original size
    angle: float  # deskew angle applied (degrees), 0.0 if none


def decode_image(data: bytes) -> np.ndarray:
    """Decode raw image bytes into a BGR ``np.ndarray``, raising ``ValueError`` on invalid input."""
    if not data:
        raise ValueError("Empty image (0 bytes).")
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Unreadable image (unsupported or corrupted file).")
    return img


def read_image(path: str | Path) -> np.ndarray:
    # read bytes first: cv2.imread fails on non-ASCII paths on Windows
    return decode_image(Path(path).read_bytes())


def estimate_skew(gray: np.ndarray, max_angle: float = 10.0, step: float = 0.5) -> float:
    """Angle (degrees) to rotate the image by so that text lines become horizontal."""
    h, w = gray.shape
    f = 800.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA) if f < 1 else gray
    _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    sh, sw = bw.shape
    center = (sw / 2.0, sh / 2.0)
    best_angle, best_score = 0.0, -1.0
    for a in np.arange(-max_angle, max_angle + 1e-6, step):
        m = cv2.getRotationMatrix2D(center, float(a), 1.0)
        rot = cv2.warpAffine(bw, m, (sw, sh), flags=cv2.INTER_NEAREST)
        profile = rot.sum(axis=1, dtype=np.float64)
        score = float(np.sum(np.diff(profile) ** 2))  # sharp row profile = straight lines
        if score > best_score:
            best_angle, best_score = float(a), score
    return best_angle


def rotate_keep_size(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def remove_shadows(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the background to flatten shadows and coloured paper."""
    bg = cv2.dilate(gray, np.ones((15, 15), np.uint8))
    bg = cv2.GaussianBlur(bg, (0, 0), 25)
    return cv2.divide(gray, np.maximum(bg, 1), scale=255)


def preprocess(
    img: np.ndarray,
    *,
    deskew: bool = True,
    resize: bool = True,
    remove_shadow: bool = True,
    denoise: bool = True,
    contrast: bool = True,
    binarize: bool = False,
) -> Prepared:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
    h, w = gray.shape

    angle = 0.0
    if deskew:
        a = estimate_skew(gray)
        if abs(a) >= 0.5:
            gray = rotate_keep_size(gray, a)
            angle = a

    scale = 1.0
    long_side = max(h, w)
    if resize and (long_side < MIN_LONG_SIDE or long_side > MAX_LONG_SIDE):
        scale = TARGET_LONG_SIDE / long_side
        gray = (
            upscale(gray, scale)
            if scale > 1
            else cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )

    if remove_shadow:
        gray = remove_shadows(gray)
    if denoise:
        gray = cv2.medianBlur(gray, 3)
    if contrast:
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if binarize:
        gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15)
    return Prepared(image=gray, scale=scale, angle=angle)


def estimate_text_height(gray: np.ndarray) -> float | None:
    """Height in pixels of the letters of the image (without reading it): the tall letters of the blobs that look like characters.
    None when there is not enough text to tell (blank crop, a picture)."""
    g = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
    k = min(1.0, 3000.0 / max(g.shape))  # estimate on at most 3000 px: fast on a big scan
    if k < 1.0:
        g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    dark_text = float(g.mean()) >= 110
    _, bw = cv2.threshold(g, 0, 255, (cv2.THRESH_BINARY_INV if dark_text else cv2.THRESH_BINARY) + cv2.THRESH_OTSU)
    n, _, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    H, W = g.shape[:2]
    w, h, area = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT], st[1:, cv2.CC_STAT_AREA]
    keep = (
        (h >= 2)
        & (h <= 0.25 * H)
        & (w <= 0.5 * W)
        & (area >= 4)
        & (w / np.maximum(h, 1) < 3.5)
        & (area >= 0.12 * w * h)
    )  # character-like: not a rule, not a frame, not dust
    if int(keep.sum()) < 8:
        return None
    return float(np.percentile(h[keep], 70)) / k


def upscale(gray: np.ndarray, factor: float) -> np.ndarray:
    """Enlarge by `factor` (> 1) the way that keeps letters sharp: steps of at most 2x with a cubic filter, then a light unsharp mask."""
    h, w = gray.shape[:2]
    nh, nw = max(1, round(h * factor)), max(1, round(w * factor))
    out, cur = gray, 1.0
    while cur * 2.0 < factor - 1e-6:
        cur *= 2.0
        out = cv2.resize(out, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(out, (0, 0), 1.2)
    return cv2.addWeighted(out, 1.6, blur, -0.6, 0)


def upscale_for_ocr(
    gray: np.ndarray, *, target: int = TARGET_TEXT_PX, max_factor: float = MAX_UPSCALE, force: float | None = None
) -> tuple[np.ndarray, float]:
    """Make small text big enough for the OCR.  -> (image to give to the OCR, factor used).

    The factor comes from the height of the letters (target / measured), so a picture that is already big, or a crop that was already
    enlarged, is left alone (factor 1.0, same array). Coordinates found on the result are divided by the factor to come back to the
    original image. `force` imposes a factor instead of measuring."""
    h, w = gray.shape[:2]
    if force is None:
        th = estimate_text_height(gray)
        f = 1.0 if not th else target / th
    else:
        f = float(force)
    f = min(f, max_factor, (MAX_PIXELS / max(h * w, 1)) ** 0.5)
    if f < 1.15:  # not worth a resampling
        return gray, 1.0
    out = upscale(gray, f)
    return out, out.shape[1] / w


def remove_table_lines(gray: np.ndarray) -> tuple[np.ndarray, bool]:
    """Erase long horizontal / vertical rules (table borders). Tesseract reads a bordered table much worse than the same
    table without its lines. -> (image without lines, True when lines were found)."""
    h, w = gray.shape[:2]
    mask = (gray < 238).astype(np.uint8) * 255  # anything that is not paper white
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w // 30), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(30, h // 45)))
    lines = cv2.bitwise_or(cv2.morphologyEx(mask, cv2.MORPH_OPEN, hk), cv2.morphologyEx(mask, cv2.MORPH_OPEN, vk))
    if int((lines > 0).sum()) < 0.0005 * h * w:
        return gray, False
    out = gray.copy()
    out[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 255
    return out, True

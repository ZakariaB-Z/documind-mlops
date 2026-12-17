"""upscale_for_ocr: small text is enlarged before the OCR, big text is left alone, the boxes come back in the original coordinates.   pytest -q tests/test_upscale.py"""

import glob
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from documind.config import TESSERACT_CMD
from documind.preprocessing import estimate_text_height, preprocess, upscale, upscale_for_ocr

FONTS = glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True) + glob.glob("C:/Windows/Fonts/arial.ttf")
LINES = [
    "INVOICE No 20231 Date 12/03/2026",
    "Laptop stand 2 250.00 500.00",
    "Total 1,240.50 MAD",
    "Customer Hamza Emba Marrakech",
]
need_font = pytest.mark.skipif(not FONTS, reason="no TrueType font on this machine")


def render(px: int) -> np.ndarray:
    f = ImageFont.truetype(FONTS[0], px)
    img = Image.new("L", (int(px * 21), int(px * 2 * len(LINES) + px)), 255)
    d = ImageDraw.Draw(img)
    for i, line in enumerate(LINES):
        d.text((px * 0.5, px * 0.4 + i * px * 2), line, font=f, fill=20)
    return np.array(img)


@need_font
def test_small_text_is_enlarged_and_big_text_is_not():
    small, big = render(8), render(30)
    out, f = upscale_for_ocr(small)
    assert f > 3 and out.shape[1] == round(small.shape[1] * f) or abs(out.shape[1] / small.shape[1] - f) < 0.01
    assert out.shape[0] > small.shape[0] * 3
    same, f1 = upscale_for_ocr(big)
    assert f1 == 1.0 and same is big  # nothing to do: the very same array comes back


@need_font
def test_text_height_is_measured_without_reading():
    for px in (8, 13, 18):
        h = estimate_text_height(render(px))
        assert h is not None and 0.6 * px < h < 1.1 * px  # the tall letters are about 0.7 x the font size


def test_blank_or_tiny_noise_is_left_alone():
    blank = np.full((60, 200), 255, np.uint8)
    assert estimate_text_height(blank) is None
    out, f = upscale_for_ocr(blank)
    assert f == 1.0 and out is blank


def test_light_text_on_a_dark_background_is_measured_too():
    g = 255 - render(10) if FONTS else None
    if g is None:
        pytest.skip("no font")
    assert estimate_text_height(g) is not None


def test_the_factor_is_capped():
    g = np.zeros((20, 40), np.uint8)
    assert upscale_for_ocr(g, force=50.0)[1] <= 6.01  # MAX_UPSCALE
    huge_factor = upscale_for_ocr(np.zeros((6000, 6000), np.uint8), force=6.0)[1]
    assert huge_factor <= (40_000_000 / 36_000_000) ** 0.5 + 0.01  # MAX_PIXELS


def test_upscale_keeps_the_dtype_and_gives_the_right_size():
    g = (np.random.default_rng(0).random((30, 50)) * 255).astype(np.uint8)
    for f in (1.5, 2.0, 3.3, 6.0):
        u = upscale(g, f)
        assert u.dtype == np.uint8 and u.shape == (round(30 * f), round(50 * f))


def test_preprocess_enlarges_a_tiny_page_and_reports_the_scale():
    img = np.full((200, 300, 3), 255, np.uint8)
    p = preprocess(img, deskew=False)
    assert p.scale > 1 and max(p.image.shape) == pytest.approx(2400, abs=3)


def _has_tesseract() -> bool:
    return bool((TESSERACT_CMD and Path(TESSERACT_CMD).is_file()) or shutil.which("tesseract"))


@need_font
@pytest.mark.skipif(not _has_tesseract(), reason="Tesseract is not installed")
def test_ocr_reads_more_words_of_a_small_image_with_the_upscale():
    from documind.ocr import run_ocr

    truth = {t.strip(".,:;") for t in " ".join(LINES).split()}
    g = render(8)
    found = lambda ws: len(truth & {w["text"].strip(".,:;") for w in ws})
    off, on = run_ocr(g, lang="eng", psm=6, upscale=False), run_ocr(g, lang="eng", psm=6, upscale=True)
    # The gain is what the upscale promises; the absolute recall depends on the font and the Tesseract build (DejaVu: 6 -> 15 of 17 words, Arial on Windows: 0 -> 8-11),
    # so the floor is a third of the words, not 70 %.
    assert found(on) >= found(off) + 4 and found(on) >= 0.4 * len(truth)
    h, w = g.shape  # the boxes are in the ORIGINAL pixels
    assert all(-1 <= x["x0"] < x["x1"] <= w + 1 and -1 <= x["y0"] < x["y1"] <= h + 1 for x in on)


@need_font
def test_table_readings_enlarge_a_small_page_until_its_letters_are_tall_enough():
    import cv2
    from documind.inference import tableprep

    small = cv2.cvtColor(render(7), cv2.COLOR_GRAY2BGR)  # 7 px letters: a small image
    g, s = tableprep.up(small)
    assert s >= 4.0 and max(g.shape) <= 6000  # the old rule stopped at 4x
    page = cv2.cvtColor(render(30), cv2.COLOR_GRAY2BGR)  # 22 px letters: the page-size rule only
    assert tableprep.up(page)[1] <= 4.0

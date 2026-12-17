"""OCR_ENGINE: which engine reads the PAGE (auto = Tesseract, RapidOCR for tiny letters / rapid = RapidOCR, Tesseract only as the fallback / tesseract = Tesseract only).
pytest -q tests/unit/test_ocr_engine_setting.py      (the tests that read a picture need `pip install rapidocr-onnxruntime`, otherwise they are skipped)
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from make_ruled_invoice import make  # noqa: E402

from documind.inference import extractor, invoice_yolo  # noqa: E402
from documind.inference.extractor import FieldExtractor  # noqa: E402
from documind.ocr import rapid  # noqa: E402


@pytest.mark.parametrize(
    "env,expected",
    [
        (None, "auto"),
        ("auto", "auto"),
        ("rapid", "rapid"),
        (" RAPID ", "rapid"),
        ("tesseract", "tesseract"),
        ("nonsense", "auto"),
    ],
)
def test_the_setting_is_read_and_a_bad_value_means_auto(monkeypatch, env, expected):
    monkeypatch.delenv("OCR_ENGINE", raising=False)
    if env is not None:
        monkeypatch.setenv("OCR_ENGINE", env)
    assert rapid.mode() == expected


def test_who_reads_the_page_depends_on_the_engine_and_not_on_the_size_of_the_letters(monkeypatch):
    monkeypatch.setattr(rapid, "available", lambda: True)
    monkeypatch.setattr(rapid, "text_height", lambda img: 20.0)  # big letters: Tesseract is fine
    monkeypatch.delenv("OCR_SMALL_ENGINE", raising=False)
    img = np.zeros((10, 10), np.uint8)
    for env, expected in (("auto", (False, False)), ("rapid", (True, True)), ("tesseract", (False, False))):
        monkeypatch.setenv("OCR_ENGINE", env)
        assert rapid.wanted(img) == expected
    monkeypatch.setenv("OCR_ENGINE", "auto")
    monkeypatch.setattr(rapid, "text_height", lambda img: 5.0)  # tiny letters: as before, RapidOCR takes over
    assert rapid.wanted(img) == (True, True)
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setattr(rapid, "available", lambda: False)  # not installed: nothing changes, Tesseract reads
    assert rapid.wanted(img) == (False, False)


def test_page_text_puts_the_words_in_reading_order():
    w = lambda t, x, y: {"text": t, "x0": x, "x1": x + 40, "y0": y, "y1": y + 20}
    words = [w("No", 120, 12), w("Invoice", 10, 10), w("Total", 10, 60), w("633.36", 200, 58), w("123", 190, 11)]
    assert rapid.page_text(words) == "Invoice No 123\nTotal 633.36" and rapid.page_text([]) == ""


class _NoBoxes:
    names = {0: "NUMBER"}
    overrides = {"imgsz": 1280}

    def predict(self, *a, **k):
        return [type("R", (), {"boxes": []})()]


def _png_bytes() -> bytes:
    import io

    buf = io.BytesIO()
    make().save(buf, "PNG")
    return buf.getvalue()


def test_with_rapid_as_the_engine_tesseract_does_not_read_the_page(monkeypatch):
    pytest.importorskip("rapidocr_onnxruntime")
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setattr(invoice_yolo, "model_available", lambda path=None: True)
    monkeypatch.setattr(invoice_yolo, "load_model", lambda path=None: _NoBoxes())

    def forbidden(*a, **k):
        raise AssertionError("Tesseract read the page although RapidOCR is the engine")

    monkeypatch.setattr(extractor, "run_ocr", forbidden)
    r = FieldExtractor(lang="eng", psm=6).extract_bytes(_png_bytes(), "inv.png")
    assert len(r["items"]) >= 2  # the table is read from the RapidOCR words alone


def test_with_rapid_as_the_engine_but_not_installed_tesseract_still_reads(monkeypatch):
    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setattr(rapid, "available", lambda: False)
    monkeypatch.setattr(invoice_yolo, "model_available", lambda path=None: True)
    monkeypatch.setattr(invoice_yolo, "load_model", lambda path=None: _NoBoxes())
    called = []
    monkeypatch.setattr(extractor, "run_ocr", lambda *a, **k: called.append(1) or [])
    FieldExtractor(lang="eng", psm=6).extract_bytes(_png_bytes(), "inv.png")
    assert called


def test_the_router_reads_the_page_text_with_rapid_when_it_is_the_engine(monkeypatch):
    pytest.importorskip("rapidocr_onnxruntime")
    import cv2
    import pytesseract

    from documind.inference import router

    monkeypatch.setenv("OCR_ENGINE", "rapid")
    monkeypatch.setattr(
        pytesseract, "image_to_string", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Tesseract was used"))
    )
    img = cv2.cvtColor(np.array(make().convert("RGB")), cv2.COLOR_RGB2BGR)
    text = router.quick_text(img)
    assert "Invoice" in text and "Description" in text

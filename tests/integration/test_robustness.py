"""Metamorphic & image-perturbation robustness integration tests (Arrange -> Act -> Assert)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageFilter

from documind.config import BASE_DIR
from documind.inference.service import DocumentService
from documind.ocr.metrics import summarize

SAMPLE_RECEIPT = BASE_DIR / "tests/data/receipt_009000.jpg"
INVARIANT_FIELDS = ("RECEIPT_NO", "SUBTOTAL", "TAX", "TOTAL", "N_ITEMS")
CER_FIELDS = ("STORE", "RECEIPT_NO", "DATE", "SUBTOTAL", "TAX", "TOTAL", "PAYMENT")


def _encode_jpeg(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _perturb_brightness_contrast(image: Image.Image) -> Image.Image:
    bright = ImageEnhance.Brightness(image).enhance(1.08)
    return ImageEnhance.Contrast(bright).enhance(1.08)


def _perturb_gaussian_blur(image: Image.Image) -> Image.Image:
    return image.filter(ImageFilter.GaussianBlur(radius=0.6))


def _perturb_rotate(angle: float):
    def _apply(image: Image.Image) -> Image.Image:
        return image.rotate(angle, resample=Image.BICUBIC, fillcolor=(255, 255, 255))

    return _apply


def _perturb_mild_noise(image: Image.Image) -> Image.Image:
    arr = np.asarray(image, dtype=np.float32)
    rng = np.random.default_rng(42)
    noisy = np.clip(arr + rng.normal(0.0, 4.0, size=arr.shape), 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)


@pytest.fixture(scope="module")
def clean_receipt_context() -> tuple[Image.Image, dict, DocumentService]:
    if not SAMPLE_RECEIPT.is_file():
        pytest.skip(f"Missing sample receipt image: {SAMPLE_RECEIPT}")
    svc = DocumentService()
    if not svc.available().get("receipt"):
        pytest.skip("Receipt detector weights not installed")
    clean_img = Image.open(SAMPLE_RECEIPT).convert("RGB")
    clean_res = svc.extract(_encode_jpeg(clean_img), "clean_receipt.jpg", doc_type="auto")
    return clean_img, clean_res, svc


@pytest.mark.slow
@pytest.mark.parametrize(
    ("name", "transform"),
    [
        ("brightness_contrast", _perturb_brightness_contrast),
        ("gaussian_blur", _perturb_gaussian_blur),
        ("rotate_plus_2deg", _perturb_rotate(2.0)),
        ("rotate_minus_2deg", _perturb_rotate(-2.0)),
        ("mild_noise", _perturb_mild_noise),
    ],
)
def test_receipt_extraction_remains_stable_under_mild_perturbations(
    clean_receipt_context: tuple[Image.Image, dict, DocumentService],
    name: str,
    transform,
) -> None:
    # Arrange
    clean_img, clean_res, svc = clean_receipt_context
    perturbed_bytes = _encode_jpeg(transform(clean_img))

    # Act
    perturbed_res = svc.extract(perturbed_bytes, f"{name}.jpg", doc_type="auto")
    clean_row = clean_res["row"]
    perturbed_row = perturbed_res["row"]
    field_pairs = [(str(clean_row[k]), str(perturbed_row.get(k, ""))) for k in CER_FIELDS]
    metrics = summarize(field_pairs)

    # Assert
    assert perturbed_res["doc_type"] == clean_res["doc_type"] == "receipt"
    for key in INVARIANT_FIELDS:
        assert perturbed_row[key] == clean_row[key], f"{name}.{key}: {perturbed_row[key]!r} != {clean_row[key]!r}"
    assert metrics["cer"] is not None and metrics["cer"] <= 0.10, (name, metrics)

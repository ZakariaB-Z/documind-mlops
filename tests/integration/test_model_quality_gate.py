"""Model quality gate integration tests (Arrange -> Act -> Assert)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from documind.config import BASE_DIR, REPORTS_DIR
from documind.inference.service import DocumentService
from documind.ocr.metrics import summarize

BASELINE_DOCS: list[tuple[str, Path, dict[str, str]]] = [
    (
        "invoice",
        BASE_DIR / "tests/data/Template14_Instance0.jpg",
        {
            "TITLE": "TAX INVOICE",
            "NUMBER": "INV/57-22/068",
            "DATE": "17-Jan-2010",
            "DUE_DATE": "19-Jun-2011",
            "TOTAL": "998.28",
            "SELLER_EMAIL": "malonejerry@example.net",
            "N_ITEMS": "5",
        },
    ),
    (
        "receipt",
        BASE_DIR / "tests/data/receipt_009000.jpg",
        {
            "STORE": "Bazar Océan",
            "RECEIPT_NO": "416234",
            "DATE": "06.09.2026",
            "SUBTOTAL": "616,04",
            "TAX": "123,21",
            "TOTAL": "739,25",
            "N_ITEMS": "10",
        },
    ),
    (
        "cheque",
        BASE_DIR / "tests/data/cheque_009000.jpg",
        {
            "CHEQUE_NO": "27948",
            "AMOUNT": "489.75",
            "CURRENCY": "MAD",
            "PLACE": "Tétouan",
            "DATE": "08.09.2020",
            "SIGNATURE": "yes",
        },
    ),
    (
        "contract",
        BASE_DIR / "tests/data/loan_agreement_en.jpg",
        {
            "LENDER": "Ahmed El Mansouri",
            "BORROWER": "Mohamed Benali",
            "BORROWER_ID": "BB987654",
            "AMOUNT": "20000.00",
            "CURRENCY": "MAD",
            "DURATION_MONTHS": "6",
            "SIGNED_LENDER": "yes",
            "SIGNED_BORROWER": "yes",
        },
    ),
]


def _load_report(filename: str) -> dict:
    path = REPORTS_DIR / filename
    if not path.is_file():
        pytest.skip(f"Missing evaluation artifact: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def test_yolo_detector_reports_exceed_minimum_quality_thresholds() -> None:
    # Arrange
    report_files = ("receipts_report.json", "cheques_report.json", "contracts_report.json")

    # Act
    summaries: dict[str, dict] = {}
    for name in report_files:
        data = _load_report(name)
        test_all = next(r for r in data["rows"] if r["split"] == "test" and r["class"] == "ALL")
        summaries[name] = test_all

    # Assert
    for name, metrics in summaries.items():
        assert metrics["precision"] >= 0.95, (name, metrics)
        assert metrics["recall"] >= 0.95, (name, metrics)
        assert metrics["mAP50"] >= 0.95, (name, metrics)
        assert metrics["mAP50-95"] >= 0.90, (name, metrics)
        assert metrics["found_rate"] >= 0.99, (name, metrics)


def test_ocr_evaluation_report_meets_cer_and_wer_thresholds() -> None:
    # Arrange
    report = _load_report("ocr_report.json")
    expected_limits = {
        "cheques": {"cer": 0.05, "wer": 0.10, "exact": 0.80},
        "contracts": {"cer": 0.10, "wer": 0.40, "exact": 0.20},
        "receipts": {"cer": 0.12, "wer": 0.25, "exact": 0.70},
    }

    # Act
    tess_sources = report["tesseract"]["sources"]
    trocr_sources = report["trocr"]["sources"]

    # Assert
    for source_name, limits in expected_limits.items():
        observed = tess_sources[source_name]["all"]
        assert observed["cer"] <= limits["cer"], (source_name, observed)
        assert observed["wer"] <= limits["wer"], (source_name, observed)
        assert observed["exact"] >= limits["exact"], (source_name, observed)
    assert trocr_sources["cheques"]["kinds"]["place"]["cer"] <= 0.03
    assert trocr_sources["cheques"]["kinds"]["place"]["exact"] >= 0.95
    assert trocr_sources["contracts"]["kinds"]["interest_rate"]["cer"] <= 0.10


@pytest.fixture(scope="module")
def baseline_extractions() -> list[tuple[str, dict[str, str], dict]]:
    missing = [str(path) for _, path, _ in BASELINE_DOCS if not path.is_file()]
    if missing:
        pytest.skip(f"Missing baseline sample image(s): {missing}")
    if torch.version.cuda is not None:
        assert torch.cuda.is_available(), "CUDA build of PyTorch is present but GPU is not active"
    svc = DocumentService()
    assert all(svc.available().values()), f"Expected all 4 detectors installed, got {svc.available()}"
    return [
        (expected_type, expected_fields, svc.extract(path.read_bytes(), path.name, doc_type="auto"))
        for expected_type, path, expected_fields in BASELINE_DOCS
    ]


@pytest.mark.slow
def test_baseline_documents_pass_routing_and_key_field_quality_gate(
    baseline_extractions: list[tuple[str, dict[str, str], dict]],
) -> None:
    # Arrange
    pairs: list[tuple[str, str]] = []
    routed_ok = 0

    # Act
    for expected_type, expected_fields, result in baseline_extractions:
        if result.get("doc_type") == expected_type:
            routed_ok += 1
        row = result["row"]
        for key, target in expected_fields.items():
            pairs.append((target, str(row.get(key, ""))))
    metrics = summarize(pairs)

    # Assert
    assert routed_ok == len(BASELINE_DOCS)
    assert metrics["cer"] is not None and metrics["cer"] <= 0.02, metrics
    assert metrics["wer"] is not None and metrics["wer"] <= 0.05, metrics
    assert metrics["exact"] is not None and metrics["exact"] >= 0.95, metrics

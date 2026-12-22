"""Unit tests for scripts/evaluate_pipeline.py (Arrange -> Act -> Assert)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from documind.config import TESSERACT_CMD
from scripts import evaluate_pipeline as ep

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DATASET = REPO_ROOT / "tests" / "fixtures" / "eval_dataset" / "ground_truth.json"


def _has_tesseract() -> bool:
    return bool(TESSERACT_CMD and Path(TESSERACT_CMD).is_file()) or shutil.which("tesseract") is not None


def test_compute_ner_metrics_perfect_match() -> None:
    # Arrange
    records = [
        {
            "expected_entities": {"vendor": "BAZAR ATLAS", "total": "72.00", "date": "22.12.2026"},
            "predicted_entities": {"vendor": "bazar atlas", "total": "72,00", "date": "22.12.2026"},
        }
    ]

    # Act
    result = ep.compute_ner_metrics(records)

    # Assert
    assert result["aggregates"]["ner_f1_macro"] == pytest.approx(1.0)
    assert result["aggregates"]["ner_precision"] == pytest.approx(1.0)
    assert result["aggregates"]["ner_recall"] == pytest.approx(1.0)
    assert result["aggregates"]["ner_exact_match"] == pytest.approx(1.0)
    assert result["aggregates"]["ner_doc_exact_match"] == pytest.approx(1.0)


def test_compute_ner_metrics_partial_mismatch() -> None:
    # Arrange
    records = [
        {
            "expected_entities": {"vendor": "A", "total": "10.00"},
            "predicted_entities": {"vendor": "A", "total": "20.00"},
        },
        {
            "expected_entities": {"vendor": "B", "total": "30.00"},
            "predicted_entities": {"vendor": "B", "total": ""},
        },
    ]

    # Act
    result = ep.compute_ner_metrics(records)
    per = result["per_entity"]
    agg = result["aggregates"]

    # Assert
    assert per["vendor"]["f1"] == pytest.approx(1.0)
    assert per["total"]["tp"] == 0
    assert per["total"]["fp"] == 1
    assert per["total"]["fn"] == 2
    assert per["total"]["f1"] == pytest.approx(0.0)
    assert agg["ner_f1_macro"] == pytest.approx(0.5)
    assert agg["ner_precision"] == pytest.approx(2 / 3, rel=1e-3)
    assert agg["ner_recall"] == pytest.approx(0.5)
    assert agg["ner_exact_match"] == pytest.approx(0.5)
    assert agg["ner_doc_exact_match"] == pytest.approx(0.0)


def test_load_offline_report_metrics_handles_missing_and_present_reports(tmp_path: Path) -> None:
    # Arrange
    empty_metrics, empty_worst = ep.load_offline_report_metrics(tmp_path)
    assert empty_metrics == {} and empty_worst == []

    (tmp_path / "ocr_report.json").write_text(
        json.dumps(
            {
                "tesseract": {"all": {"cer": 0.05, "wer": 0.12, "exact": 0.8}},
                "trocr": {"all": {"cer": 0.04, "wer": 0.10, "exact": 0.85}},
                "worst": [{"cer": 0.5, "truth": "abc", "read": "abd"}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "receipts_report.json").write_text(
        json.dumps({"rows": [{"split": "test", "class": "ALL", "precision": 0.99, "recall": 0.98, "mAP50": 0.995}]}),
        encoding="utf-8",
    )

    # Act
    metrics, worst = ep.load_offline_report_metrics(tmp_path)

    # Assert
    assert metrics["offline_ocr_tesseract_cer"] == pytest.approx(0.05)
    assert metrics["offline_ocr_trocr_exact"] == pytest.approx(0.85)
    assert metrics["offline_yolo_receipts_mAP50"] == pytest.approx(0.995)
    assert metrics["offline_yolo_receipts_f1"] > 0.98
    assert len(worst) == 1


@pytest.mark.skipif(not _has_tesseract(), reason="Tesseract not available")
def test_evaluate_pipeline_end_to_end_logs_mlflow_and_artifacts(tmp_path: Path) -> None:
    # Arrange
    mlflow_mod = pytest.importorskip("mlflow")
    out_dir = tmp_path / "eval_out"
    db_path = tmp_path / "mlflow.db"
    art_dir = tmp_path / "mlruns"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    # Act
    rc = ep.main(
        [
            "--dataset",
            str(EVAL_DATASET),
            "--output-dir",
            str(out_dir),
            "--mlflow-uri",
            tracking_uri,
            "--artifact-dir",
            str(art_dir),
            "--experiment",
            "documind-ci-evaluation-test",
        ]
    )

    # Assert
    assert rc == 0
    summary = json.loads((out_dir / "eval_summary.json").read_text(encoding="utf-8"))
    errors = json.loads((out_dir / "errors_sample.json").read_text(encoding="utf-8"))
    assert summary["passed"] is True
    assert summary["num_samples"] == 4
    for key in (
        "ocr_cer",
        "ocr_wer",
        "ocr_mean_confidence",
        "ner_f1_macro",
        "ner_f1_total",
        "ner_precision",
        "ner_recall",
        "ner_exact_match",
    ):
        assert key in summary["metrics"]
    assert "dataset_errors" in errors
    assert "tesseract_version" in summary["metadata"]
    assert "python_version" in summary["metadata"]

    client = mlflow_mod.MlflowClient(tracking_uri=tracking_uri)
    exp = client.get_experiment_by_name("documind-ci-evaluation-test")
    assert exp is not None
    runs = client.search_runs(experiment_ids=[exp.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert "ocr_cer" in run.data.metrics
    assert "ner_f1_macro" in run.data.metrics
    assert "tesseract_version" in run.data.params
    eval_artifacts = {a.path for a in client.list_artifacts(run.info.run_id, "evaluation")}
    assert {"evaluation/eval_summary.json", "evaluation/errors_sample.json"} <= eval_artifacts
    cfg_artifacts = {a.path for a in client.list_artifacts(run.info.run_id, "config")}
    assert "config/config.yaml" in cfg_artifacts


@pytest.mark.skipif(not _has_tesseract(), reason="Tesseract not available")
def test_evaluate_pipeline_returns_nonzero_on_threshold_regression(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Arrange
    out_dir = tmp_path / "fail_out"

    # Act
    rc = ep.main(
        [
            "--dataset",
            str(EVAL_DATASET),
            "--output-dir",
            str(out_dir),
            "--no-mlflow",
            "--min-confidence",
            "1.01",
            "--max-cer",
            "0.0",
        ]
    )
    out = capsys.readouterr().out

    # Assert
    assert rc == 1
    assert "VERDICT: FAIL" in out
    errors = json.loads((out_dir / "errors_sample.json").read_text(encoding="utf-8"))
    assert errors["samples_with_errors"] >= 1

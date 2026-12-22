"""Unit tests for Prometheus /metrics, structured JSON logs, telemetry, and drift detection (Arrange -> Act -> Assert)."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

from documind.api import main as api_main
from documind.inference import BaseDocumentExtractor, DocumentService
from scripts import drift_report


class _StubExtractor(BaseDocumentExtractor):
    doc_type = "receipt"
    csv_filename = "receipts.csv"

    def is_available(self) -> bool:
        return True

    def get_columns(self) -> list[str]:
        return ["file", "TOTAL"]

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        return {
            "file": filename,
            "fields": [
                {
                    "label": "TOTAL",
                    "text": "SENSITIVE_SECRET_123",
                    "confidence": 0.92,
                    "bbox": [0, 0, 10, 10],
                    "page": 1,
                }
            ],
            "items": [],
            "warnings": [],
            "row": {"file": filename, "TOTAL": "SENSITIVE_SECRET_123"},
            "columns": self.get_columns(),
        }


def _png_bytes(width: int = 120, height: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (210, 220, 230)).save(buf, format="PNG")
    return buf.getvalue()


def test_metrics_endpoint_tracks_requests_errors_latency_routing_and_confidence() -> None:
    # Arrange
    svc = DocumentService(extractors={"receipt": _StubExtractor()})
    client = TestClient(api_main.create_app(document_service=svc, history_recorder=lambda u, r, m, d: None))
    img_bytes = _png_bytes()

    # Act
    ok_res = client.post(
        "/extract",
        params={"doc_type": "receipt"},
        files={"file": ("ok.png", img_bytes, "image/png")},
    )
    err_res = client.post(
        "/extract",
        params={"doc_type": "receipt"},
        files={"file": ("empty.png", b"", "image/png")},
    )
    metrics_res = client.get("/metrics")
    body = metrics_res.text

    # Assert
    assert ok_res.status_code == 200
    assert err_res.status_code == 400
    assert metrics_res.status_code == 200
    assert "text/plain" in metrics_res.headers["content-type"]
    assert "documind_extraction_requests_total" in body
    assert 'documind_extraction_errors_total{endpoint="/extract",http_status="400"}' in body
    assert 'documind_extraction_latency_seconds_count{doc_type="receipt",endpoint="/extract"}' in body
    assert 'documind_routed_documents_total{doc_type="receipt",source="manual"}' in body
    assert 'documind_ocr_confidence_count{doc_type="receipt"}' in body


def test_structured_json_logs_contain_required_fields_and_zero_sensitive_text(caplog) -> None:
    # Arrange
    svc = DocumentService(extractors={"receipt": _StubExtractor()})
    client = TestClient(api_main.create_app(document_service=svc, history_recorder=lambda u, r, m, d: None))
    caplog.set_level(logging.INFO, logger="documind.api")

    # Act
    res = client.post(
        "/extract",
        params={"doc_type": "receipt"},
        headers={"X-Request-ID": "req-audit-42"},
        files={"file": ("private_scan.png", _png_bytes(), "image/png")},
    )
    records = [json.loads(rec.message) for rec in caplog.records if rec.name == "documind.api"]

    # Assert
    assert res.status_code == 200
    assert res.headers["X-Request-ID"] == "req-audit-42"
    assert len(records) >= 1
    evt = records[-1]
    assert evt["request_id"] == "req-audit-42"
    assert evt["doc_type"] == "receipt"
    assert evt["status"] == "success"
    assert evt["mean_confidence"] == 0.92
    assert evt["warning_count"] == 0
    assert isinstance(evt["latency_ms"], int)
    raw_log = json.dumps(evt)
    assert "SENSITIVE_SECRET_123" not in raw_log
    assert "private_scan.png" not in raw_log


def test_inference_telemetry_appends_jsonl_image_and_confidence_stats(monkeypatch, tmp_path: Path) -> None:
    # Arrange
    telemetry_file = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("DOCUMIND_TELEMETRY_PATH", str(telemetry_file))
    svc = DocumentService(extractors={"receipt": _StubExtractor()})
    client = TestClient(api_main.create_app(document_service=svc, history_recorder=lambda u, r, m, d: None))

    # Act
    res = client.post(
        "/extract",
        params={"doc_type": "receipt"},
        files={"file": ("receipt.png", _png_bytes(160, 240), "image/png")},
    )
    rows = [json.loads(line) for line in telemetry_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Assert
    assert res.status_code == 200
    assert len(rows) == 1
    row = rows[0]
    assert row["width"] == 160 and row["height"] == 240
    assert row["doc_type"] == "receipt"
    assert row["mean_confidence"] == 0.92
    assert "brightness_mean" in row and "blur_laplacian_var" in row


def test_drift_report_detects_distribution_shift_and_exports_html_report(tmp_path: Path) -> None:
    # Arrange
    rng = np.random.default_rng(123)
    n = 60
    ref_df = pd.DataFrame(
        {
            "doc_type": ["invoice"] * 40 + ["receipt"] * 20,
            "width": rng.normal(1200, 50, n),
            "height": rng.normal(1600, 60, n),
            "aspect_ratio": rng.normal(1.33, 0.05, n),
            "brightness_mean": rng.normal(230.0, 4.0, n),
            "contrast_std": rng.normal(50.0, 3.0, n),
            "blur_laplacian_var": rng.normal(700.0, 40.0, n),
            "mean_confidence": rng.normal(0.92, 0.02, n),
            "warning_count": np.zeros(n),
            "latency_ms": rng.normal(800.0, 50.0, n),
        }
    )
    drifted_df = pd.DataFrame(
        {
            "doc_type": ["cheque"] * 50 + ["receipt"] * 10,
            "width": rng.normal(640, 40, n),
            "height": rng.normal(400, 30, n),
            "aspect_ratio": rng.normal(0.62, 0.05, n),
            "brightness_mean": rng.normal(120.0, 8.0, n),
            "contrast_std": rng.normal(22.0, 3.0, n),
            "blur_laplacian_var": rng.normal(120.0, 20.0, n),
            "mean_confidence": rng.normal(0.58, 0.05, n),
            "warning_count": np.full(n, 3.0),
            "latency_ms": rng.normal(2400.0, 150.0, n),
        }
    )

    # Act
    summary = drift_report.generate_drift_report(ref_df, drifted_df, out_dir=tmp_path)
    html_file = tmp_path / "drift_report.html"
    json_file = tmp_path / "drift_summary.json"

    # Assert
    assert html_file.is_file()
    assert json_file.is_file()
    assert summary["drift_detected"] is True
    assert summary["drift_score"] > 0.8
    assert summary["features"]["mean_confidence"]["drift_detected"] is True
    assert summary["features"]["doc_type"]["drift_detected"] is True
    assert "DocuMind Input &amp; Confidence Drift Report" in html_file.read_text(encoding="utf-8")


def test_prometheus_alert_rules_reference_exported_metrics() -> None:
    # Arrange
    import yaml

    from documind import monitoring
    from documind.config import BASE_DIR

    rules_path = BASE_DIR / "config" / "prometheus_alert_rules.yml"
    expected_alerts = {
        "DocuMindAPIDown",
        "DocuMindHighErrorRate",
        "DocuMindClientErrorSpike",
        "DocuMindHighExtractionLatency",
        "DocuMindLowOCRConfidence",
    }

    # Act
    payload = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    rules = [rule for group in payload["groups"] for rule in group["rules"]]
    alert_names = {rule["alert"] for rule in rules}
    metrics_text = monitoring.render_prometheus_metrics()[0].decode("utf-8")

    # Assert
    assert expected_alerts == alert_names
    for metric in (
        "documind_extraction_errors_total",
        "documind_extraction_requests_total",
        "documind_extraction_latency_seconds",
        "documind_ocr_confidence",
    ):
        assert metric in metrics_text
        assert any(metric in rule["expr"] for rule in rules)


def test_grafana_dashboard_json_uses_provisioned_datasource_and_real_metrics() -> None:
    # Arrange
    from documind import monitoring
    from documind.config import BASE_DIR

    dashboard_path = BASE_DIR / "config" / "grafana" / "dashboards" / "documind_observability.json"
    metrics_text = monitoring.render_prometheus_metrics()[0].decode("utf-8")

    # Act
    dashboard = json.loads(dashboard_path.read_text(encoding="utf-8"))
    panels = dashboard["panels"]

    # Assert
    assert dashboard["uid"] == "documind-mlops-observability"
    assert len(panels) == 10
    for panel in panels:
        assert panel["datasource"]["uid"] == "documind-prometheus"
        assert panel["targets"]
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == "documind-prometheus"
            assert target["expr"].strip()
    all_exprs = "\n".join(t["expr"] for p in panels for t in p["targets"])
    for metric in (
        "up{job=",
        "documind_extraction_requests_total",
        "documind_extraction_errors_total",
        "documind_extraction_latency_seconds_bucket",
        "documind_routed_documents_total",
        "documind_ocr_confidence_sum",
    ):
        assert metric in all_exprs
        base = metric.split("{", 1)[0].removesuffix("_bucket").removesuffix("_sum")
        if base != "up":
            assert base in metrics_text

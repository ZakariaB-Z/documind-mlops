"""Unit tests validating n8n workflows and GET /monitoring/drift (Arrange -> Act -> Assert)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from documind.api import main as api_main
from documind.config import BASE_DIR
from documind.inference import BaseDocumentExtractor, DocumentService

WORKFLOWS_DIR = BASE_DIR / "n8n" / "workflows"
EXPECTED_WORKFLOWS = (
    "01_document_intake_ocr_routing.json",
    "02_health_and_drift_monitoring_alert.json",
    "03_hitl_review_queue_digest.json",
    "04_validated_dataset_export_retraining_prep.json",
)
_ROUTE_RX = re.compile(r"\+\s*'(/[a-zA-Z0-9_/{}-]+)")


class _DummyExtractor(BaseDocumentExtractor):
    doc_type = "receipt"
    csv_filename = "receipts.csv"

    def is_available(self) -> bool:
        return True

    def get_columns(self) -> list[str]:
        return ["file", "TOTAL"]

    def extract_bytes(self, data: bytes, filename: str = "document") -> dict[str, Any]:
        return {
            "file": filename,
            "fields": [{"label": "TOTAL", "text": "10.00", "confidence": 0.95, "bbox": [0, 0, 10, 10], "page": 1}],
            "items": [],
            "warnings": [],
            "row": {"file": filename, "TOTAL": "10.00"},
            "columns": self.get_columns(),
        }


def _load_workflow(name: str) -> dict[str, Any]:
    return json.loads((WORKFLOWS_DIR / name).read_text(encoding="utf-8"))


def test_all_n8n_workflows_have_valid_structure_and_connections() -> None:
    # Arrange
    loaded = {name: _load_workflow(name) for name in EXPECTED_WORKFLOWS}

    # Act & Assert
    for name, wf in loaded.items():
        assert wf["name"], name
        assert wf["active"] is False, name
        assert isinstance(wf["settings"], dict) and wf["settings"].get("executionOrder") == "v1", name
        nodes = wf["nodes"]
        assert isinstance(nodes, list) and len(nodes) >= 5, name

        node_ids = [n["id"] for n in nodes]
        node_names = [n["name"] for n in nodes]
        assert len(node_ids) == len(set(node_ids)), f"Duplicate node IDs in {name}"
        assert len(node_names) == len(set(node_names)), f"Duplicate node names in {name}"
        valid_names = set(node_names)

        connections = wf["connections"]
        assert isinstance(connections, dict) and connections, name
        for src_name, outputs in connections.items():
            assert src_name in valid_names, f"Unknown source node {src_name!r} in {name}"
            for branch_list in outputs.get("main", []):
                for edge in branch_list:
                    assert edge["node"] in valid_names, f"Unknown target node {edge['node']!r} in {name}"


def test_n8n_workflows_target_real_fastapi_routes_without_hardcoded_secrets() -> None:
    # Arrange
    app = api_main.create_app(
        document_service=DocumentService(extractors={"receipt": _DummyExtractor()}),
        history_recorder=lambda u, r, m, d: None,
    )
    registered_paths = set(app.openapi()["paths"].keys())
    discovered_api_paths: set[str] = set()

    # Act
    for name in EXPECTED_WORKFLOWS:
        raw = (WORKFLOWS_DIR / name).read_text(encoding="utf-8")
        assert "hooks.slack.com/services/T" not in raw, name
        assert "Bearer eyJ" not in raw, name

        wf = json.loads(raw)
        for node in wf["nodes"]:
            if node["type"] != "n8n-nodes-base.httpRequest":
                continue
            url = str(node.get("parameters", {}).get("url", ""))
            for match in _ROUTE_RX.findall(url):
                discovered_api_paths.add(match)

    # Assert
    expected_routes = {
        "/extract",
        "/health",
        "/monitoring/drift",
        "/auth/login",
        "/review",
        "/review/counts",
        "/stats",
        "/dataset/export",
    }
    assert expected_routes.issubset(discovered_api_paths)
    assert discovered_api_paths.issubset(registered_paths), discovered_api_paths - registered_paths


def test_monitoring_drift_endpoint_handles_insufficient_data_and_detects_shift(monkeypatch, tmp_path: Path) -> None:
    # Arrange
    telemetry_file = tmp_path / "telemetry.jsonl"
    monkeypatch.setenv("DOCUMIND_TELEMETRY_PATH", str(telemetry_file))
    client = TestClient(
        api_main.create_app(
            document_service=DocumentService(extractors={"receipt": _DummyExtractor()}),
            history_recorder=lambda u, r, m, d: None,
        )
    )

    # Act (empty telemetry)
    empty_res = client.get("/monitoring/drift")

    # Assert
    assert empty_res.status_code == 200
    assert empty_res.json()["overall_status"] == "insufficient_data"
    assert empty_res.json()["drift_detected"] is False

    # Arrange (clean baseline followed by degraded confidence & shifted distribution)
    rows = []
    for i in range(15):
        rows.append(
            {
                "doc_type": "invoice",
                "width": 1200 + i,
                "height": 1600 + i,
                "aspect_ratio": 1.33,
                "brightness_mean": 230.0,
                "contrast_std": 50.0,
                "blur_laplacian_var": 700.0 + i,
                "mean_confidence": 0.93,
                "warning_count": 0,
                "latency_ms": 600 + i,
            }
        )
    for i in range(15):
        rows.append(
            {
                "doc_type": "cheque",
                "width": 640 + i,
                "height": 380 + i,
                "aspect_ratio": 0.59,
                "brightness_mean": 110.0,
                "contrast_std": 19.0,
                "blur_laplacian_var": 90.0 + i,
                "mean_confidence": 0.52,
                "warning_count": 3,
                "latency_ms": 2600 + i,
            }
        )
    telemetry_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Act
    drift_res = client.get("/monitoring/drift")
    payload = drift_res.json()

    # Assert
    assert drift_res.status_code == 200
    assert payload["overall_status"] in ("warning", "critical")
    assert payload["drift_detected"] is True
    assert payload["reference_rows"] == 15 and payload["current_rows"] == 15
    assert payload["features"]["mean_confidence"]["drift_detected"] is True
    assert payload["features"]["doc_type"]["drift_detected"] is True

"""Observability utilities: Prometheus metrics, privacy-safe JSON logs, and inference telemetry."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from .config import DATA_DIR

_LOG = logging.getLogger("documind.api")
_TELEMETRY_LOCK = threading.Lock()

EXTRACTION_REQUESTS_TOTAL = Counter(
    "documind_extraction_requests_total",
    "Total document extraction requests",
    ["endpoint", "status"],
)
EXTRACTION_ERRORS_TOTAL = Counter(
    "documind_extraction_errors_total",
    "Total failed document extraction requests",
    ["endpoint", "http_status"],
)
EXTRACTION_LATENCY_SECONDS = Histogram(
    "documind_extraction_latency_seconds",
    "Document extraction latency in seconds",
    ["endpoint", "doc_type"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
ROUTED_DOCUMENTS_TOTAL = Counter(
    "documind_routed_documents_total",
    "Total extracted documents by resolved doc_type and routing source",
    ["doc_type", "source"],
)
OCR_CONFIDENCE_HISTOGRAM = Histogram(
    "documind_ocr_confidence",
    "Mean OCR field confidence per extracted document",
    ["doc_type"],
    buckets=(0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 1.0),
)


def new_request_id(header_value: str | None = None) -> str:
    """Return client-supplied request ID (bounded/sanitized) or generate a fresh hex ID."""
    cleaned = (header_value or "").strip()
    if cleaned and len(cleaned) <= 64 and all(ch.isalnum() or ch in "-_." for ch in cleaned):
        return cleaned
    return uuid.uuid4().hex[:16]


def render_prometheus_metrics() -> tuple[bytes, str]:
    """Serialize Prometheus metrics payload and content-type header."""
    return generate_latest(), CONTENT_TYPE_LATEST


def telemetry_path() -> Path:
    """Resolve JSONL inference telemetry destination (overridable via DOCUMIND_TELEMETRY_PATH)."""
    override = os.getenv("DOCUMIND_TELEMETRY_PATH")
    return Path(override) if override else (DATA_DIR / "monitoring" / "inference_telemetry.jsonl")


def summarize_result_stats(result: dict[str, Any]) -> dict[str, Any]:
    """Extract aggregate confidence, field count, and warning count without document text."""
    fields = result.get("fields") or []
    confs = [float(f["confidence"]) for f in fields if isinstance(f.get("confidence"), (int, float))]
    mean_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
    warnings_list = result.get("warnings") or []
    return {
        "doc_type": str(result.get("doc_type") or "unknown"),
        "doc_type_source": str(result.get("doc_type_source") or "auto"),
        "mean_confidence": mean_conf,
        "field_count": len(fields),
        "warning_count": len(warnings_list),
    }


def _decode_first_frame(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    if data[:5] == b"%PDF-":
        try:
            from .preprocessing.pdf import pdf_to_images

            pages = pdf_to_images(data, dpi=72)
            return pages[0] if pages else None
        except Exception:
            return None
    arr = np.frombuffer(data, dtype=np.uint8)
    try:
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def compute_image_stats(data: bytes, result: dict[str, Any] | None = None) -> dict[str, float | int]:
    """Compute lightweight image geometry, brightness, contrast, and blur telemetry."""
    frame = _decode_first_frame(data)
    if frame is not None and frame.size > 0:
        height, width = int(frame.shape[0]), int(frame.shape[1])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        aspect = round(height / max(width, 1), 4)
        brightness = round(float(np.mean(gray)), 2)
        contrast = round(float(np.std(gray)), 2)
        blur_var = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
        return {
            "width": width,
            "height": height,
            "aspect_ratio": aspect,
            "brightness_mean": brightness,
            "contrast_std": contrast,
            "blur_laplacian_var": blur_var,
        }

    pages = (result or {}).get("pages") or []
    width, height = 0, 0
    if pages and isinstance(pages[0], dict):
        if "width" in pages[0] and "height" in pages[0]:
            width, height = int(pages[0]["width"]), int(pages[0]["height"])
        elif isinstance(pages[0].get("size"), (list, tuple)) and len(pages[0]["size"]) == 2:
            width, height = int(pages[0]["size"][0]), int(pages[0]["size"][1])
    aspect = round(height / max(width, 1), 4) if width > 0 else 0.0
    return {
        "width": width,
        "height": height,
        "aspect_ratio": aspect,
        "brightness_mean": 0.0,
        "contrast_std": 0.0,
        "blur_laplacian_var": 0.0,
    }


def _emit_structured_log(payload: dict[str, Any], level: int = logging.INFO) -> None:
    if not _LOG.handlers and not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")
    _LOG.log(level, json.dumps(payload, separators=(",", ":"), ensure_ascii=False))


def record_extraction_success(
    *,
    request_id: str,
    endpoint: str,
    result: dict[str, Any],
    data: bytes,
    latency_seconds: float,
    http_status: int = 200,
) -> dict[str, Any]:
    """Update Prometheus metrics, emit structured JSON log, and append telemetry JSONL."""
    stats = summarize_result_stats(result)
    latency_ms = max(0, int(round(latency_seconds * 1000)))
    doc_type = stats["doc_type"]
    source = stats["doc_type_source"]

    EXTRACTION_REQUESTS_TOTAL.labels(endpoint=endpoint, status="success").inc()
    EXTRACTION_LATENCY_SECONDS.labels(endpoint=endpoint, doc_type=doc_type).observe(max(0.0, latency_seconds))
    ROUTED_DOCUMENTS_TOTAL.labels(doc_type=doc_type, source=source).inc()
    OCR_CONFIDENCE_HISTOGRAM.labels(doc_type=doc_type).observe(stats["mean_confidence"])

    log_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "document_extraction",
        "request_id": request_id,
        "endpoint": endpoint,
        "doc_type": doc_type,
        "doc_type_source": source,
        "status": "success",
        "http_status": http_status,
        "latency_ms": latency_ms,
        "mean_confidence": stats["mean_confidence"],
        "field_count": stats["field_count"],
        "warning_count": stats["warning_count"],
    }
    _emit_structured_log(log_payload, level=logging.INFO)

    telemetry_record = {
        **log_payload,
        **compute_image_stats(data, result),
    }
    try:
        out_file = telemetry_path()
        out_file.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(telemetry_record, ensure_ascii=False) + "\n"
        with _TELEMETRY_LOCK:
            with out_file.open("a", encoding="utf-8") as handle:
                handle.write(line)
    except Exception as exc:
        _LOG.debug("inference telemetry write skipped: %s", exc)
    return telemetry_record


def record_extraction_error(
    *,
    request_id: str,
    endpoint: str,
    doc_type: str,
    http_status: int,
    latency_seconds: float,
    error_code: str,
) -> None:
    """Update Prometheus error counters and emit structured JSON warning log."""
    latency_ms = max(0, int(round(latency_seconds * 1000)))
    EXTRACTION_REQUESTS_TOTAL.labels(endpoint=endpoint, status="error").inc()
    EXTRACTION_ERRORS_TOTAL.labels(endpoint=endpoint, http_status=str(http_status)).inc()
    EXTRACTION_LATENCY_SECONDS.labels(endpoint=endpoint, doc_type=doc_type or "unknown").observe(
        max(0.0, latency_seconds)
    )

    log_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": "document_extraction",
        "request_id": request_id,
        "endpoint": endpoint,
        "doc_type": doc_type or "unknown",
        "doc_type_source": "auto" if doc_type == "auto" else "manual",
        "status": "error",
        "http_status": int(http_status),
        "error_type": error_code,
        "latency_ms": latency_ms,
        "mean_confidence": 0.0,
        "field_count": 0,
        "warning_count": 0,
    }
    _emit_structured_log(log_payload, level=logging.WARNING)


def monotonic_elapsed(start: float) -> float:
    """Return elapsed seconds since ``time.perf_counter()`` timestamp ``start``."""
    return max(0.0, time.perf_counter() - start)


__all__ = [
    "EXTRACTION_ERRORS_TOTAL",
    "EXTRACTION_LATENCY_SECONDS",
    "EXTRACTION_REQUESTS_TOTAL",
    "OCR_CONFIDENCE_HISTOGRAM",
    "ROUTED_DOCUMENTS_TOTAL",
    "compute_image_stats",
    "monotonic_elapsed",
    "new_request_id",
    "record_extraction_error",
    "record_extraction_success",
    "render_prometheus_metrics",
    "summarize_result_stats",
    "telemetry_path",
]

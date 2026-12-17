# DocuMind Architecture

## System Overview

DocuMind is a multi-document OCR and structured field-extraction system supporting **invoices**, **receipts**, **cheques**, and **loan contracts** (English & French). It cleanly separates a **FastAPI** inference/persistence backend ([src/documind/api/](../src/documind/api)) from a lightweight **Streamlit** UI ([streamlit_app.py](../streamlit_app.py)), connected by SOLID interfaces under [src/documind/](../src/documind).

```mermaid
flowchart LR
    UI["Streamlit UI (Dockerfile.ui / streamlit_app.py)"] -->|HTTP / REST| API["FastAPI Backend (Dockerfile.api / documind.api.main)"]
    API --> PG["PostgreSQL 16 (users, sessions, history)"]
    API --> SCANS["Scan Store (data/scans/)"]
    API --> MON["Monitoring: /metrics + JSON Logs + JSONL Telemetry"]
    MON --> PROM["Prometheus (config/prometheus.yml)"]
    MON --> DRIFT["Drift Report (GET /monitoring/drift & scripts/drift_report.py -> reports/drift/)"]
    N8N["n8n Workflows (n8n/workflows/)"] -->|Webhook / Cron -> REST| API
    API --> SVC["DocumentService (documind.inference.service)"]
    SVC --> ROUTER["Document Router (documind.inference.router)"]
    ROUTER -->|invoice| INV["YOLO11s + Rules Table OCR"]
    ROUTER -->|receipt| REC["YOLO11s + ocr_box"]
    ROUTER -->|cheque| CHQ["YOLO11s + ocr_box + Cheque Rules"]
    ROUTER -->|contract| CON["YOLO11s + Contract Text Rules"]
    INV & REC & CHQ & CON --> OCR["OCR Ensemble: Fine-Tuned TrOCR + Tesseract + Handwriting TrOCR + RapidOCR"]
    OCR --> VAL["Arithmetic & Format Checks + CSV / PDF Export"]
    ML["MLflow SQLite Registry (scripts/register_models.py -> mlflow.db)"] -.->|Tracks 5 Versioned Models| SVC
```

## Directory Layout

| Directory / File | Purpose |
| :--- | :--- |
| [src/documind/api/](../src/documind/api) | FastAPI DI factory (`main.py`), strict Pydantic schemas (`schemas.py`), and PostgreSQL router (`accounts.py`) |
| [src/documind/monitoring.py](../src/documind/monitoring.py) | Prometheus metrics (`/metrics`), privacy-safe JSON logs, and image/confidence JSONL telemetry |
| [src/documind/data/](../src/documind/data) | Dataset inspection, FATURA/generator conversion (`prepare_*.py`), and OCR crop builders |
| [src/documind/features/](../src/documind/features) | Line/cell layout clustering (`layout.py`) and regex/amount patterns (`patterns.py`) |
| [src/documind/inference/](../src/documind/inference) | Extractor protocols (`interfaces.py`), `DocumentService`, router, YOLO+OCR pipelines, checks, and exports |
| [src/documind/ocr/](../src/documind/ocr) | OCR protocols (`interfaces.py`), Tesseract (`engine.py`), fine-tuned `TrOCRRecognizer` (`trocr.py`), ensemble voting |
| [src/documind/preprocessing/](../src/documind/preprocessing) | Stage A canonical page rectification (`canonical.py`), deskewing, upscaling, and PDF rasterization |
| [src/documind/training/](../src/documind/training) | YOLO11s & TrOCR training CLIs and evaluation scripts |
| [src/documind/ui/](../src/documind/ui) | Streamlit views, theme, charts, helpers, and `ApiBackend` HTTP client |
| [config/config.yaml](../config/config.yaml) | Default paths, OCR engine parameters, API limits, and database URL |
| [config/prometheus.yml](../config/prometheus.yml) | Prometheus scrape target configuration for the FastAPI `/metrics` endpoint |
| [n8n/](../n8n) | 4 importable n8n JSON workflows (OCR routing, health/drift alerts, HITL digest, dataset export) |
| [scripts/](../scripts) | MLflow model registration (`register_models.py`), drift reporting (`drift_report.py`), `run_checks.ps1`, `load_test.js` |
| [tests/](../tests) | Unit tests (`tests/unit/`) and integration/QA tests (`tests/integration/`) |

## Configuration & Container Hierarchy

Settings in [config.py](../src/documind/config.py) load in increasing order of precedence:
1. Built-in code defaults
2. [config/config.yaml](../config/config.yaml)
3. `.env` in the repository root
4. Process environment variables (`TESSERACT_CMD`, `TESSDATA_PREFIX`, `OCR_LANG`, `DATABASE_URL`, `MLFLOW_TRACKING_URI`, etc.)

In Docker Compose ([docker-compose.yml](../docker-compose.yml)), `Dockerfile.api` bundles Linux Tesseract (`eng+fra`) + OpenCV runtime libraries and mounts `./models`, `./data/scans`, `./data/monitoring`, and `./reports` from the host, while `Dockerfile.ui` runs Streamlit with zero ML/CV binary dependencies.

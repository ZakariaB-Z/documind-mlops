# DocuMind AI

Multi-document OCR and structured field extraction for **invoices**, **receipts**, **cheques**, and **loan contracts** using **YOLO11s** field detectors, fine-tuned **TrOCR**, **Tesseract OCR**, **FastAPI**, **PostgreSQL 16**, and **Streamlit**.

## Project Layout

```text
documind_backend/
├── config/config.yaml        # Default paths, OCR, API, and DB settings
├── config/prometheus.yml     # Prometheus scrape configuration for FastAPI /metrics
├── data/                     # raw/, interim/, processed/, scans/, monitoring/
├── docs/                     # architecture.md, training.md
├── models/                   # Fine-tuned *_yolo.pt and ocr_trocr/
├── n8n/                      # n8n automation & MLOps JSON workflows + guide
├── notebooks/                # Training notebooks (YOLO11s & TrOCR)
├── reports/                  # Evaluation JSON/TXT reports, drift/, and figures/
├── scripts/                  # Synthetic generators, MLflow registration, drift report, quality gate
├── src/documind/             # Installable Python package (api, data, features, inference, ocr, preprocessing, training, ui, monitoring)
├── streamlit_app.py          # Streamlit frontend entrypoint
├── tests/                    # Unit & integration QA tests (see tests/README.md)
├── Dockerfile.api            # Lean FastAPI + Tesseract + CPU PyTorch image
├── Dockerfile.ui             # Lightweight Streamlit-only UI image
├── docker-compose.yml        # PostgreSQL, API, UI + optional MLflow & Prometheus profiles
├── pyproject.toml            # PEP 621 build, ruff, black, pytest, coverage config
└── sonar-project.properties  # SonarQube source/test/coverage configuration
```

## Setup (Conda + Editable Package)

1. Create/activate the Python 3.11 Conda environment with CUDA PyTorch (`torch==2.11.0+cu128` for NVIDIA GPUs), then install the package with dev and MLOps tooling:
   ```powershell
   conda activate documind
   pip install -e ".[dev,mlops]" --no-build-isolation
   ```
2. Configure environment variables:
   ```powershell
   copy .env.example .env
   ```
   Ensure `TESSERACT_CMD` (and `TESSDATA_PREFIX` if using Conda Tesseract) points to an installation with `eng` and `fra` language data.
3. Start PostgreSQL for local API runs:
   ```powershell
   docker compose up -d postgres
   ```

### Trained Model Weights (`models/`)

Trained weights (~329 MB total) are excluded from Git tracking via `.gitignore`. Place the 5 model artifacts from your release archive (or train them via [docs/training.md](docs/training.md)) into `models/`:
- `models/invoices_yolo.pt`
- `models/receipts_yolo.pt`
- `models/cheques_yolo.pt`
- `models/contracts_yolo.pt`
- `models/ocr_trocr/`

Fast unit and mocked integration tests (`.\scripts\run_checks.ps1`) run without trained weights.

## Running the App Locally

- **FastAPI Backend** (includes `GET /health`, `POST /extract`, `POST /extract/batch`, and `GET /metrics`):
  ```powershell
  uvicorn documind.api.main:app --reload --port 8000
  ```
- **Streamlit Frontend** (in a second terminal):
  ```powershell
  streamlit run streamlit_app.py
  ```

## Docker Compose Full Stack

Start PostgreSQL, the FastAPI backend (`Dockerfile.api`), and the Streamlit UI (`Dockerfile.ui`) with models and scans mounted cleanly as host volumes:

```powershell
docker compose up -d --build
```

Include optional **n8n workflow automation** (`http://127.0.0.1:5678`, see [n8n/README.md](n8n/README.md)) with the `automation` profile, or add **MLflow UI** (`http://127.0.0.1:5000`), **Prometheus** (`http://127.0.0.1:9090`), and **n8n** together with the `observability` profile:

```powershell
docker compose --profile automation up -d --build
docker compose --profile observability up -d --build
```

## MLflow Model Registry, Monitoring & Drift Detection

- **Register all 5 pre-trained models** (no retraining) in the local SQLite registry (`mlflow.db` + `mlruns/`):
  ```powershell
  python scripts/register_models.py
  mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  ```
- **Structured logs, Prometheus metrics & telemetry**: `POST /extract` and `POST /extract/batch` emit privacy-safe JSON logs, increment Prometheus metrics exposed at `GET /metrics`, and append non-PII image/confidence stats to `data/monitoring/inference_telemetry.jsonl`.
- **Generate HTML & JSON drift report** (PSI + Scipy KS / Chi2 checks into `reports/drift/`):
  ```powershell
  python scripts/drift_report.py
  python scripts/drift_report.py --demo
  ```

## Quality Gates & Testing

Run lint, formatting checks, and the fast unit/integration test suite (`-m "not slow"`) in one command:

```powershell
.\scripts\run_checks.ps1
```

Include slow live-GPU model quality gates and metamorphic robustness tests plus branch `coverage.xml`:

```powershell
.\scripts\run_checks.ps1 -Full
```

See [docs/architecture.md](docs/architecture.md), [docs/training.md](docs/training.md), [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md), and [tests/README.md](tests/README.md) for details.

# DocuMind — Container Registry & Cloud Deployment Guide

DocuMind builds and publishes two versioned Docker images to **GitHub Container Registry (GHCR)** via the `publish-images` job in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) whenever `lint-and-test`, `sonarqube`, `evaluation`, and `docker-validate` pass on `main`:

- **API image:** `ghcr.io/zakariab-z/documind-api:latest` (and immutable `:sha-<7chars>`)
  - Base: `python:3.11-slim`
  - Includes `tesseract-ocr` (`eng` + `fra`), `poppler-utils` (`pdftoppm`), `libgl1`, `libglib2.0-0`, CPU PyTorch, and FastAPI backend
  - Non-root runtime (`USER 10001:10001`), healthcheck on `GET /health` (`:8000`)
- **UI image:** `ghcr.io/zakariab-z/documind-ui:latest` (and immutable `:sha-<7chars>`)
  - Base: `python:3.11-slim`
  - Lightweight Streamlit frontend only (no PyTorch, YOLO, TrOCR, OpenCV, or Tesseract)
  - Non-root runtime (`USER 10001:10001`), healthcheck on `GET /_stcore/health` (`:8501`)

> If packages are private on GHCR, authenticate first with a GitHub Personal Access Token (`read:packages`):
> `echo "$GHCR_TOKEN" | docker login ghcr.io -u "<github-user>" --password-stdin`

## Pull & Run Published Images Locally

Create a `.env` file from `.env.example` (never commit real secrets), ensure your trained model weights are in `./models/`, and run:

```bash
docker pull ghcr.io/zakariab-z/documind-api:latest
docker pull ghcr.io/zakariab-z/documind-ui:latest

docker network create documind-net

docker run -d --name documind-api --network documind-net -p 8000:8000 \
  --env-file .env \
  -e DOCUMIND_BASE_DIR=/app \
  -v "${PWD}/models:/app/models:ro" \
  -v "${PWD}/data/scans:/app/data/scans" \
  -v "${PWD}/data/monitoring:/app/data/monitoring" \
  ghcr.io/zakariab-z/documind-api:latest

docker run -d --name documind-ui --network documind-net -p 8501:8501 \
  -e DOCUMIND_API_URL=http://documind-api:8000 \
  ghcr.io/zakariab-z/documind-ui:latest
```

Pin a specific commit in production by replacing `:latest` with `:sha-<7chars>`.

## Azure App Service / Container Apps Deployment

### Recommended Sizing (RAM & CPU)

| Service | Minimum Tier | Recommended Tier | Notes |
| --- | --- | --- | --- |
| `documind-api` | **B2** (2 vCPU / **3.5 GB RAM**) | **B2/B3** or Container Apps **4 GiB RAM / 2 vCPU** | CPU PyTorch + YOLO11s + TrOCR peaks around ~2.5 GiB RSS after warmup. **Avoid B1 (1.75 GB RAM)** — the container will OOM once models load. |
| `documind-ui` | **B1** (1 vCPU / **1.75 GB RAM**) | Container Apps **0.5–1 GiB RAM / 0.5 vCPU** | Lightweight Streamlit client only (~150–250 MB RSS). |

### Key Environment Variables & Probes

- **`documind-api`**
  - Port: `8000` (`WEBSITES_PORT=8000` on App Service)
  - Health probe: `GET /health` (startup probe timeout >= 30 s)
  - Required env vars: `DATABASE_URL` (PostgreSQL 16 connection string from secret store), `DOCUMIND_BASE_DIR=/app`, `TESSERACT_CMD=/usr/bin/tesseract`, `OCR_LANG=eng+fra`
  - Storage mount: attach persistent volume (Azure Files / Blob mount) at `/app/models` (read-only) containing `invoices_yolo.pt`, `receipts_yolo.pt`, `cheques_yolo.pt`, `contracts_yolo.pt`, and `ocr_trocr/`, plus `/app/data/scans` and `/app/data/monitoring`.
- **`documind-ui`**
  - Port: `8501` (`WEBSITES_PORT=8501` on App Service)
  - Health probe: `GET /_stcore/health`
  - Required env var: `DOCUMIND_API_URL=https://<your-api-hostname>`

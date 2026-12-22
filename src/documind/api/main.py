"""FastAPI backend with Dependency Inversion for extraction services and persistence."""

from __future__ import annotations

import io
import time
import zipfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import psycopg
import psycopg_pool
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, Response

from .. import monitoring
from ..config import MAX_UPLOAD_MB
from ..inference.extractor import ModelNotFound
from ..inference.interfaces import DocumentExtractionService
from ..inference.service import CSV_NAMES, DocumentService
from . import accounts
from .schemas import BatchJsonResponse, FormatParam, HealthResponse

HistoryRecorder = Callable[[dict[str, Any] | None, dict[str, Any], int, bytes | None], None]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        accounts.init_db()
    except Exception as exc:
        print(
            f"WARNING: PostgreSQL is not reachable ({type(exc).__name__}). "
            "Check DATABASE_URL and that the server is running (docker compose up -d)."
        )
    try:
        yield
    finally:
        accounts.close_db()


def get_document_service(request: Request) -> DocumentExtractionService:
    """Resolve the injected ``DocumentExtractionService`` from application state."""
    svc = getattr(request.app.state, "document_service", None)
    if svc is None:
        svc = DocumentService()
        request.app.state.document_service = svc
    return svc


def _default_history_recorder(
    user: dict[str, Any] | None,
    result: dict[str, Any],
    duration_ms: int,
    image_bytes: bytes | None = None,
) -> None:
    accounts.save_history(user, result, duration_ms, image_bytes)


def get_history_recorder(request: Request) -> HistoryRecorder:
    """Resolve the injected history persistence callable from application state."""
    recorder = getattr(request.app.state, "history_recorder", None)
    if recorder is None:
        recorder = _default_history_recorder
        request.app.state.history_recorder = recorder
    return recorder


DOC_TYPE = Query(
    "auto",
    description="auto = the router decides; or force a registered document type (invoice / receipt / cheque / contract)",
)


ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".pdf"})
ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/jpeg",
        "image/jpg",
        "image/png",
        "image/webp",
        "image/bmp",
        "image/x-ms-bmp",
        "image/tiff",
        "application/pdf",
        "application/x-pdf",
        "application/octet-stream",
    }
)


async def read_upload(f: UploadFile) -> bytes:
    """Validate file size, extension, and MIME type and return uploaded bytes."""
    filename = f.filename or "document"
    data = await f.read()
    if not data:
        raise HTTPException(400, f"{filename}: empty file")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"{filename}: larger than {MAX_UPLOAD_MB} MB")
    suffix = Path(filename).suffix.lower()
    if suffix and suffix not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(422, f"{filename}: unsupported file extension '{suffix}' (allowed: {allowed})")
    mime = (f.content_type or "").split(";")[0].strip().lower()
    if mime and mime not in ALLOWED_MIME_TYPES:
        raise HTTPException(422, f"{filename}: unsupported media type '{mime}'")
    return data


def _run(svc: DocumentExtractionService, data: bytes, filename: str, doc_type: str) -> dict[str, Any]:
    try:
        return svc.extract(data, filename, doc_type)
    except ModelNotFound as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _run_invoice_model(svc: DocumentExtractionService):
    try:
        return svc.invoice()
    except ModelNotFound as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _csv_name(svc: DocumentExtractionService, doc_type: str) -> str:
    fn = getattr(svc, "_csv_name", None)
    if callable(fn):
        return fn(doc_type)
    return CSV_NAMES.get(doc_type, f"{doc_type}.csv")


def create_app(
    document_service: DocumentExtractionService | None = None,
    history_recorder: HistoryRecorder | None = None,
) -> FastAPI:
    """Application factory enabling Dependency Injection in production and tests."""
    application = FastAPI(title="DocuMind AI - extraction API", version="1.0", lifespan=lifespan)
    application.state.document_service = document_service or DocumentService()
    application.state.history_recorder = history_recorder or _default_history_recorder
    application.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @application.exception_handler(psycopg.OperationalError)
    @application.exception_handler(psycopg_pool.PoolTimeout)
    async def _database_down(_request: Request, _exc: Exception):
        return JSONResponse(
            {
                "detail": "The database (PostgreSQL) is not reachable. Check DATABASE_URL and that the server is running."
            },
            status_code=503,
        )

    application.include_router(accounts.router)

    @application.get("/health", response_model=HealthResponse)
    def health(svc: DocumentExtractionService = Depends(get_document_service)):
        av = svc.available()
        try:
            accounts.q("SELECT 1")
            database = "ok"
        except Exception:
            database = "unreachable"
        return {
            "status": "ok",
            "model_present": any(av.values()),
            "models": av,
            "model_loaded": svc.invoice_loaded,
            "database": database,
        }

    @application.get("/model")
    def model_info(svc: DocumentExtractionService = Depends(get_document_service)):
        """Return installed models, CSV column schemas, and invoice model metadata."""
        av = svc.available()
        out: dict[str, Any] = {"models": av, "types": {}}
        if av.get("invoice"):
            ex = _run_invoice_model(svc)
            out.update({"classes": ex.classes, "columns": ex.columns, "meta": ex.meta})
            out["types"]["invoice"] = {"columns": ex.columns, "csv": _csv_name(svc, "invoice")}
        for doc_type, is_avail in av.items():
            if doc_type != "invoice" and is_avail:
                out["types"][doc_type] = {"columns": svc.columns(doc_type), "csv": _csv_name(svc, doc_type)}
        if not any(av.values()):
            raise HTTPException(503, "No model is installed yet.")
        return out

    @application.get("/metrics", include_in_schema=True, tags=["monitoring"])
    def prometheus_metrics():
        """Expose Prometheus metrics for scraping extraction traffic, latency, and confidence."""
        payload, content_type = monitoring.render_prometheus_metrics()
        return Response(payload, media_type=content_type)

    @application.get("/monitoring/drift", include_in_schema=True, tags=["monitoring"])
    def monitoring_drift(
        psi_threshold: float = Query(0.2, ge=0.01, le=2.0),
        significance: float = Query(0.05, gt=0.0, lt=0.5),
        min_rows: int = Query(20, ge=4, le=10000),
    ):
        """Evaluate statistical input and OCR confidence drift on recent inference telemetry."""
        from ..drift import evaluate_current_drift

        return evaluate_current_drift(
            psi_threshold=psi_threshold,
            significance=significance,
            min_rows=min_rows,
        )

    @application.post("/extract")
    async def extract(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
        format: FormatParam = Query("json"),
        doc_type: str = DOC_TYPE,
        user=Depends(accounts.user_or_none),
        svc: DocumentExtractionService = Depends(get_document_service),
        record_history: HistoryRecorder = Depends(get_history_recorder),
    ):
        """Extract one image or PDF into JSON or a single-type CSV response."""
        request_id = monitoring.new_request_id(request.headers.get("X-Request-ID"))
        response.headers["X-Request-ID"] = request_id
        t0 = time.perf_counter()
        try:
            data = await read_upload(file)
            result = _run(svc, data, file.filename or "document", doc_type)
        except ValueError as exc:
            monitoring.record_extraction_error(
                request_id=request_id,
                endpoint="/extract",
                doc_type=doc_type,
                http_status=422,
                latency_seconds=monitoring.monotonic_elapsed(t0),
                error_code=type(exc).__name__,
            )
            raise HTTPException(422, str(exc)) from exc
        except HTTPException as exc:
            monitoring.record_extraction_error(
                request_id=request_id,
                endpoint="/extract",
                doc_type=doc_type,
                http_status=exc.status_code,
                latency_seconds=monitoring.monotonic_elapsed(t0),
                error_code=type(exc).__name__,
            )
            raise
        elapsed = monitoring.monotonic_elapsed(t0)
        monitoring.record_extraction_success(
            request_id=request_id,
            endpoint="/extract",
            result=result,
            data=data,
            latency_seconds=elapsed,
            http_status=200,
        )
        record_history(user, result, int(elapsed * 1000), data)
        if format == "csv":
            csv_name = _csv_name(svc, result["doc_type"])
            return Response(
                svc.to_csv(result["doc_type"], [result]),
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="{csv_name}"', "X-Request-ID": request_id},
            )
        return result

    @application.post("/extract/batch")
    async def extract_batch(
        request: Request,
        files: list[UploadFile] = File(...),
        format: FormatParam = Query("csv"),
        doc_type: str = DOC_TYPE,
        svc: DocumentExtractionService = Depends(get_document_service),
    ):
        """Extract multiple files into per-type CSVs (or a ZIP archive when mixed)."""
        request_id = monitoring.new_request_id(request.headers.get("X-Request-ID"))
        results, errors = [], []
        for f in files:
            t_file = time.perf_counter()
            try:
                raw_bytes = await read_upload(f)
                res = _run(svc, raw_bytes, f.filename or "document", doc_type)
                results.append(res)
                monitoring.record_extraction_success(
                    request_id=request_id,
                    endpoint="/extract/batch",
                    result=res,
                    data=raw_bytes,
                    latency_seconds=monitoring.monotonic_elapsed(t_file),
                    http_status=200,
                )
            except (ValueError, HTTPException) as exc:
                status_code = exc.status_code if isinstance(exc, HTTPException) else 422
                monitoring.record_extraction_error(
                    request_id=request_id,
                    endpoint="/extract/batch",
                    doc_type=doc_type,
                    http_status=status_code,
                    latency_seconds=monitoring.monotonic_elapsed(t_file),
                    error_code=type(exc).__name__,
                )
                errors.append({"file": f.filename, "error": getattr(exc, "detail", str(exc))})
        counts: dict[str, int] = {}
        for r in results:
            csv_name = _csv_name(svc, r["doc_type"])
            counts[csv_name] = counts.get(csv_name, 0) + 1
        if format == "json":
            return BatchJsonResponse(results=results, errors=errors, csv_files=counts).model_dump()
        csvs = svc.csv_files(results) if results else {}
        headers = {
            "X-Errors": str(len(errors)),
            "X-Doc-Types": ",".join(sorted({r["doc_type"] for r in results})),
            "X-Request-ID": request_id,
        }
        if len(csvs) == 1:
            name, content = next(iter(csvs.items()))
            return Response(
                content,
                media_type="text/csv; charset=utf-8",
                headers={**headers, "Content-Disposition": f'attachment; filename="{name}"'},
            )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, content in csvs.items():
                z.writestr(name, content)
        return Response(
            buf.getvalue(),
            media_type="application/zip",
            headers={**headers, "Content-Disposition": 'attachment; filename="extractions.zip"'},
        )

    @application.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/docs")

    return application


app = create_app()

__all__ = [
    "ALLOWED_EXTENSIONS",
    "ALLOWED_MIME_TYPES",
    "HistoryRecorder",
    "app",
    "create_app",
    "get_document_service",
    "get_history_recorder",
    "lifespan",
    "read_upload",
]

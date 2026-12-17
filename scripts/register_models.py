"""Register all 5 existing DocuMind models in a local SQLite MLflow Registry without retraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
import yaml

from documind.config import BASE_DIR, CONFIG_PATH, MODELS_DIR, REPORTS_DIR

DEFAULT_EXPERIMENT = "documind-models"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_yaml_params() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    ocr = raw.get("ocr", {})
    api = raw.get("api", {})
    paths = raw.get("paths", {})
    return {
        "ocr_lang": str(ocr.get("lang", "eng+fra")),
        "ocr_psm": int(ocr.get("psm", 6)),
        "ocr_upscale": bool(ocr.get("upscale", True)),
        "ocr_text_px": int(ocr.get("text_px", 24)),
        "ocr_reconstruct": str(ocr.get("reconstruct", "auto")),
        "ocr_handwriting": str(ocr.get("handwriting", "auto")),
        "pdf_dpi": int(api.get("pdf_dpi", 200)),
        "pretrained_yolo": str(paths.get("pretrained_yolo", "yolo11s.pt")),
    }


def _yolo_metrics(report_path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    if not report_path.is_file():
        return {}, {}
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    metrics: dict[str, float] = {}
    for row in payload.get("rows", []):
        if row.get("class") != "ALL":
            continue
        split = row.get("split", "eval")
        for src_key, dst_key in (
            ("precision", "precision"),
            ("recall", "recall"),
            ("mAP50", "mAP50"),
            ("mAP50-95", "mAP50_95"),
            ("found_rate", "found_rate"),
        ):
            val = row.get(src_key)
            if isinstance(val, (int, float)):
                metrics[f"{split}_{dst_key}"] = round(float(val), 6)
    extra_params = {"imgsz": payload.get("imgsz")} if payload.get("imgsz") is not None else {}
    return metrics, extra_params


def _trocr_metrics(report_path: Path) -> dict[str, float]:
    if not report_path.is_file():
        return {}
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    metrics: dict[str, float] = {}
    for engine in ("trocr", "tesseract"):
        block = payload.get(engine, {})
        all_block = block.get("all", {})
        for key in ("cer", "wer", "exact"):
            val = all_block.get(key)
            if isinstance(val, (int, float)):
                metrics[f"{engine}_all_{key}"] = round(float(val), 6)
        for src_name, src_block in block.get("sources", {}).items():
            src_all = src_block.get("all", {})
            for key in ("cer", "wer", "exact"):
                val = src_all.get(key)
                if isinstance(val, (int, float)):
                    metrics[f"{engine}_{src_name}_{key}"] = round(float(val), 6)
    return metrics


def _model_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "documind-invoices-yolo",
            "doc_type": "invoice",
            "framework": "ultralytics-yolo11s",
            "artifact_path": MODELS_DIR / "invoices_yolo.pt",
            "report_path": REPORTS_DIR / "invoices_report.json",
            "description": "DocuMind YOLO11s invoice layout & field detector (20 FATURA classes).",
        },
        {
            "name": "documind-receipts-yolo",
            "doc_type": "receipt",
            "framework": "ultralytics-yolo11s",
            "artifact_path": MODELS_DIR / "receipts_yolo.pt",
            "report_path": REPORTS_DIR / "receipts_report.json",
            "description": "DocuMind YOLO11s thermal receipt field & line-item detector.",
        },
        {
            "name": "documind-cheques-yolo",
            "doc_type": "cheque",
            "framework": "ultralytics-yolo11s",
            "artifact_path": MODELS_DIR / "cheques_yolo.pt",
            "report_path": REPORTS_DIR / "cheques_report.json",
            "description": "DocuMind YOLO11s bank cheque field & MICR detector.",
        },
        {
            "name": "documind-contracts-yolo",
            "doc_type": "contract",
            "framework": "ultralytics-yolo11s",
            "artifact_path": MODELS_DIR / "contracts_yolo.pt",
            "report_path": REPORTS_DIR / "contracts_report.json",
            "description": "DocuMind YOLO11s loan agreement field & signature detector.",
        },
        {
            "name": "documind-ocr-trocr",
            "doc_type": "all",
            "framework": "huggingface-trocr",
            "artifact_path": MODELS_DIR / "ocr_trocr" / "model.safetensors",
            "config_path": MODELS_DIR / "ocr_trocr" / "config.json",
            "report_path": REPORTS_DIR / "ocr_report.json",
            "description": "DocuMind fine-tuned TrOCR-small printed/semi-printed line recognizer.",
        },
    ]


def _ensure_experiment(client: MlflowClient, name: str, artifact_dir: Path) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return client.create_experiment(name=name, artifact_location=artifact_dir.resolve().as_uri())


def register_all_models(
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Log metrics/params/manifests and register all 5 existing DocuMind models."""
    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    art_dir = artifact_dir or (BASE_DIR / "mlruns")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    experiment_id = _ensure_experiment(client, DEFAULT_EXPERIMENT, art_dir)
    mlflow.set_experiment(DEFAULT_EXPERIMENT)
    shared_params = _load_yaml_params()

    summaries: list[dict[str, Any]] = []
    for spec in _model_specs():
        model_name: str = spec["name"]
        weight_path: Path = spec["artifact_path"]
        report_path: Path = spec["report_path"]
        if not weight_path.is_file():
            raise FileNotFoundError(f"Missing trained weights for {model_name}: {weight_path}")

        existing_versions = client.search_model_versions(f"name='{model_name}'")
        if existing_versions and not force:
            latest = max(existing_versions, key=lambda mv: int(mv.version))
            summaries.append(
                {
                    "name": model_name,
                    "version": str(latest.version),
                    "status": "existing",
                    "run_id": latest.run_id,
                    "weight_mb": round(weight_path.stat().st_size / (1024 * 1024), 2),
                }
            )
            continue

        if spec["framework"] == "ultralytics-yolo11s":
            metrics, extra_params = _yolo_metrics(report_path)
        else:
            metrics = _trocr_metrics(report_path)
            extra_params = {"model_dir": str(weight_path.parent.relative_to(BASE_DIR)).replace("\\", "/")}

        sha256 = _sha256_file(weight_path)
        size_mb = round(weight_path.stat().st_size / (1024 * 1024), 2)
        rel_weight = str(weight_path.relative_to(BASE_DIR)).replace("\\", "/")

        manifest = {
            "model_name": model_name,
            "doc_type": spec["doc_type"],
            "framework": spec["framework"],
            "weights_path": rel_weight,
            "size_mb": size_mb,
            "sha256": sha256,
            "report_path": str(report_path.relative_to(BASE_DIR)).replace("\\", "/") if report_path.is_file() else None,
            "retrained": False,
        }
        cfg_path = spec.get("config_path")
        if isinstance(cfg_path, Path) and cfg_path.is_file():
            manifest["model_config"] = json.loads(cfg_path.read_text(encoding="utf-8"))

        with mlflow.start_run(experiment_id=experiment_id, run_name=f"register-{model_name}") as run:
            mlflow.log_params(
                {
                    **shared_params,
                    **extra_params,
                    "doc_type": spec["doc_type"],
                    "framework": spec["framework"],
                    "weights_path": rel_weight,
                }
            )
            if metrics:
                mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "doc_type": spec["doc_type"],
                    "weights_sha256": sha256,
                    "retrained": "false",
                }
            )
            mlflow.log_dict(manifest, "model_reference/manifest.json")
            if report_path.is_file():
                mlflow.log_artifact(str(report_path), artifact_path="evaluation")

            try:
                client.create_registered_model(
                    name=model_name,
                    tags={"project": "documind", "doc_type": spec["doc_type"]},
                    description=spec["description"],
                )
            except MlflowException:
                pass

            mv = client.create_model_version(
                name=model_name,
                source=f"{run.info.artifact_uri}/model_reference",
                run_id=run.info.run_id,
                tags={"weights_sha256": sha256, "doc_type": spec["doc_type"]},
                description=f"Registered pre-trained weights from {rel_weight} (sha256={sha256[:12]}).",
            )
            client.set_registered_model_alias(model_name, "Champion", mv.version)
            summaries.append(
                {
                    "name": model_name,
                    "version": str(mv.version),
                    "status": "registered",
                    "run_id": run.info.run_id,
                    "weight_mb": size_mb,
                }
            )

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Register existing DocuMind models in local MLflow SQLite registry.")
    parser.add_argument(
        "--tracking-uri", default=None, help="Override MLflow tracking URI (default sqlite:///mlflow.db)"
    )
    parser.add_argument(
        "--force", action="store_true", help="Create a new version even if the model is already registered"
    )
    args = parser.parse_args()
    rows = register_all_models(tracking_uri=args.tracking_uri, force=args.force)
    for row in rows:
        print(
            f"[{row['status']}] {row['name']} v{row['version']} "
            f"(size={row['weight_mb']} MB, run_id={row['run_id']})"
        )


if __name__ == "__main__":
    main()

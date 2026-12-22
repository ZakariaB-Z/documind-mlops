"""Lightweight OCR + NLP/NER evaluation gate with MLflow logging and error sampling.

Reuses existing DocuMind primitives (no model weights or retraining required):
  - ``documind.preprocessing.image.read_image``
  - ``documind.ocr.engine.run_ocr``
  - ``documind.ocr.metrics.{cer, wer, summarize}``
  - ``documind.inference.postprocess.apply_rules``
  - ``documind.inference.dates.find_dates``
  - ``documind.features.patterns.parse_amount``

Logs OCR metrics (CER, WER, mean confidence), NLP/NER metrics (per-entity F1,
F1 macro, precision, recall, Exact Match), offline report summaries (when
``reports/*_report.json`` are present), runtime engine/package versions,
``config/config.yaml``, ``eval_summary.json``, and ``errors_sample.json`` to MLflow.

Usage:
    python scripts/evaluate_pipeline.py
    python scripts/evaluate_pipeline.py --max-cer 0.15 --min-f1 0.85 --min-exact-match 0.80
    python scripts/evaluate_pipeline.py --no-mlflow --output-dir eval_artifacts
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import cv2
import yaml

from documind.config import BASE_DIR, CONFIG_PATH, OCR_LANG, OCR_PSM, REPORTS_DIR, TESSERACT_CMD
from documind.features.patterns import parse_amount
from documind.inference.dates import find_dates
from documind.inference.postprocess import apply_rules
from documind.ocr.engine import run_ocr
from documind.ocr.metrics import cer, summarize, wer
from documind.preprocessing.image import read_image

DEFAULT_EXPERIMENT = "documind-ci-evaluation"
DEFAULT_DATASET = BASE_DIR / "tests" / "fixtures" / "eval_dataset" / "ground_truth.json"
DEFAULT_OUTPUT_DIR = BASE_DIR / "eval_artifacts"
ENTITY_KEYS = ("document_type", "vendor", "date", "subtotal", "tax", "total")


def _safe_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _tesseract_version() -> str:
    exe = TESSERACT_CMD or shutil.which("tesseract")
    if not exe:
        return "not-found"
    try:
        proc = subprocess.run([exe, "--version"], capture_output=True, text=True, check=False, timeout=5)
        first = (proc.stdout or proc.stderr).splitlines()
        return first[0].strip() if first else "unknown"
    except Exception:
        return "unavailable"


def collect_runtime_metadata() -> dict[str, str]:
    """Collect active OCR engine, Python, and ML package versions for reproducibility."""
    return {
        "python_version": platform.python_version(),
        "tesseract_version": _tesseract_version(),
        "pytesseract_version": _safe_pkg_version("pytesseract"),
        "torch_version": _safe_pkg_version("torch"),
        "transformers_version": _safe_pkg_version("transformers"),
        "ultralytics_version": _safe_pkg_version("ultralytics"),
        "mlflow_version": _safe_pkg_version("mlflow"),
        "pillow_version": _safe_pkg_version("pillow"),
        "ocr_lang": OCR_LANG,
        "ocr_psm": str(OCR_PSM),
        "pretrained_ocr_mode": os.getenv("DOCUMIND_PRETRAINED_OCR", "auto"),
        "handwriting_mode": os.getenv("DOCUMIND_HANDWRITING", "auto"),
    }


def _load_yaml_config_summary() -> dict[str, str]:
    if not CONFIG_PATH.is_file():
        return {}
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8")) or {}
    ocr = raw.get("ocr", {})
    api = raw.get("api", {})
    return {
        "cfg_ocr_lang": str(ocr.get("lang", "eng+fra")),
        "cfg_ocr_psm": str(ocr.get("psm", 6)),
        "cfg_ocr_upscale": str(ocr.get("upscale", True)),
        "cfg_ocr_text_px": str(ocr.get("text_px", 24)),
        "cfg_pdf_dpi": str(api.get("pdf_dpi", 200)),
    }


def _group_ocr_lines(words: list[dict[str, Any]]) -> list[str]:
    ordered = sorted(words, key=lambda item: (float(item["y0"]), float(item["x0"])))
    grouped: list[list[Any]] = []
    for word in ordered:
        cy = (float(word["y0"]) + float(word["y1"])) / 2.0
        height = max(1.0, float(word["y1"]) - float(word["y0"]))
        if grouped and abs(cy - grouped[-1][0]) <= max(8.0, height * 0.6):
            grouped[-1][1].append(word)
        else:
            grouped.append([cy, [word]])
    return [
        " ".join(str(w["text"]) for w in sorted(line_words, key=lambda z: float(z["x0"]))) for _, line_words in grouped
    ]


def _normalize_text(value: str) -> str:
    return " ".join((value or "").strip().split())


def _normalize_amount_str(value: str | None) -> str:
    if not value:
        return ""
    parsed = parse_amount(str(value))
    return f"{parsed:.2f}" if parsed is not None else _normalize_text(str(value))


def _normalize_date_str(value: str | None) -> str:
    if not value:
        return ""
    found = find_dates(str(value))
    if found:
        return found[0].date.strftime("%d.%m.%Y")
    return _normalize_text(str(value))


def _classify_doc_type(text: str) -> str:
    low = text.lower()
    if "invoice" in low or "facture" in low:
        return "invoice"
    if "ticket" in low or "receipt" in low or "reçu" in low or "recu" in low:
        return "receipt"
    return "unknown"


def _normalize_entity(key: str, value: str) -> str:
    if key in ("subtotal", "tax", "total"):
        return _normalize_amount_str(value)
    if key == "date":
        return _normalize_date_str(value)
    return _normalize_text(value).casefold()


def extract_document_entities(image_path: Path, lang: str = OCR_LANG, psm: int = OCR_PSM) -> dict[str, Any]:
    """Run DocuMind Tesseract OCR + rule-based field extraction on a single image."""
    bgr = read_image(image_path)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    words = run_ocr(gray, lang=lang, psm=psm, handwriting=False)
    lines = _group_ocr_lines(words)
    full_text = _normalize_text(" ".join(lines))
    mean_confidence = round(sum(float(w["conf"]) / 100.0 for w in words) / max(1, len(words)), 4) if words else 0.0

    rules = apply_rules(words, [], width=float(width), height=float(height), page=1)
    by_label = {str(f["label"]): str(f.get("text", "")) for f in rules.get("fields", [])}

    vendor = _normalize_text(lines[0]) if lines else ""
    date_val = _normalize_date_str(by_label.get("DATE") or full_text)
    entities = {
        "document_type": _classify_doc_type(full_text),
        "vendor": vendor,
        "date": date_val,
        "subtotal": _normalize_amount_str(by_label.get("SUB_TOTAL")),
        "tax": _normalize_amount_str(by_label.get("TAX")),
        "total": _normalize_amount_str(by_label.get("TOTAL")),
    }
    return {
        "text": full_text,
        "word_count": len(words),
        "mean_confidence": mean_confidence,
        "entities": entities,
        "raw_rule_fields": by_label,
    }


def compute_ner_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-entity precision/recall/F1, macro F1, and Exact Match across documents."""
    stats: dict[str, dict[str, int]] = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "support": 0, "exact": 0})
    all_keys: set[str] = set()
    docs_exact = 0
    total_fields = 0
    exact_fields = 0

    for rec in records:
        expected_map: dict[str, str] = rec["expected_entities"]
        predicted_map: dict[str, str] = rec["predicted_entities"]
        keys = sorted(set(expected_map) | set(predicted_map))
        doc_all_ok = bool(keys)
        for key in keys:
            all_keys.add(key)
            exp_raw = str(expected_map.get(key, ""))
            pred_raw = str(predicted_map.get(key, ""))
            exp_norm = _normalize_entity(key, exp_raw)
            pred_norm = _normalize_entity(key, pred_raw)

            if exp_norm:
                stats[key]["support"] += 1
                total_fields += 1
            if exp_norm and pred_norm and exp_norm == pred_norm:
                stats[key]["tp"] += 1
                stats[key]["exact"] += 1
                exact_fields += 1
            else:
                doc_all_ok = False
                if pred_norm:
                    stats[key]["fp"] += 1
                if exp_norm:
                    stats[key]["fn"] += 1
        if doc_all_ok:
            docs_exact += 1

    per_entity: dict[str, dict[str, float | int]] = {}
    f1_scores: list[float] = []
    tot_tp = tot_fp = tot_fn = 0
    for key in sorted(all_keys):
        tp, fp, fn, sup, ex = (
            stats[key]["tp"],
            stats[key]["fp"],
            stats[key]["fn"],
            stats[key]["support"],
            stats[key]["exact"],
        )
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec_s = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec_s / (prec + rec_s)) if (prec + rec_s) else 0.0
        em = ex / sup if sup else 0.0
        per_entity[key] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": sup,
            "precision": round(prec, 4),
            "recall": round(rec_s, 4),
            "f1": round(f1, 4),
            "exact_match": round(em, 4),
        }
        if sup > 0:
            f1_scores.append(f1)

    micro_prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else 0.0
    micro_rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else 0.0
    return {
        "per_entity": per_entity,
        "aggregates": {
            "ner_f1_macro": round(sum(f1_scores) / len(f1_scores), 4) if f1_scores else 0.0,
            "ner_precision": round(micro_prec, 4),
            "ner_recall": round(micro_rec, 4),
            "ner_exact_match": round(exact_fields / total_fields, 4) if total_fields else 0.0,
            "ner_doc_exact_match": round(docs_exact / len(records), 4) if records else 0.0,
        },
    }


def load_offline_report_metrics(reports_dir: Path) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Read summary metrics and worst OCR samples from existing ``reports/*_report.json`` files."""
    metrics: dict[str, float] = {}
    worst_samples: list[dict[str, Any]] = []

    ocr_report = reports_dir / "ocr_report.json"
    if ocr_report.is_file():
        payload = json.loads(ocr_report.read_text(encoding="utf-8"))
        for engine in ("tesseract", "trocr"):
            all_block = payload.get(engine, {}).get("all", {})
            for key in ("cer", "wer", "exact"):
                val = all_block.get(key)
                if isinstance(val, (int, float)):
                    metrics[f"offline_ocr_{engine}_{key}"] = round(float(val), 4)
        for sample in payload.get("worst", [])[:5]:
            if isinstance(sample, dict):
                worst_samples.append(sample)

    for doc_name in ("receipts", "cheques", "contracts"):
        rep = reports_dir / f"{doc_name}_report.json"
        if not rep.is_file():
            continue
        payload = json.loads(rep.read_text(encoding="utf-8"))
        test_all = next(
            (r for r in payload.get("rows", []) if r.get("split") == "test" and r.get("class") == "ALL"), None
        )
        if not test_all:
            continue
        prec = test_all.get("precision")
        rec_s = test_all.get("recall")
        map50 = test_all.get("mAP50")
        if isinstance(map50, (int, float)):
            metrics[f"offline_yolo_{doc_name}_mAP50"] = round(float(map50), 4)
        if isinstance(prec, (int, float)) and isinstance(rec_s, (int, float)) and (prec + rec_s) > 0:
            metrics[f"offline_yolo_{doc_name}_f1"] = round(
                2 * float(prec) * float(rec_s) / (float(prec) + float(rec_s)), 4
            )

    return metrics, worst_samples


def evaluate_dataset(
    dataset_path: Path,
    output_dir: Path,
    *,
    reports_dir: Path = REPORTS_DIR,
    max_cer: float = 0.15,
    max_wer: float = 0.25,
    min_confidence: float = 0.70,
    min_f1: float = 0.85,
    min_exact_match: float = 0.80,
) -> dict[str, Any]:
    """Evaluate DocuMind OCR + rule-based NER on ``dataset_path`` and write JSON artifacts."""
    manifest = json.loads(dataset_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    if not samples:
        raise ValueError(f"No samples found in dataset manifest: {dataset_path}")

    text_pairs: list[tuple[str, str]] = []
    confidences: list[float] = []
    records: list[dict[str, Any]] = []
    dataset_errors: list[dict[str, Any]] = []

    for item in samples:
        img_path = (dataset_path.parent / item["image"]).resolve()
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing evaluation image for sample {item['id']}: {img_path}")
        extracted = extract_document_entities(img_path)
        ref_text = _normalize_text(item["reference_text"])
        hyp_text = extracted["text"]
        sample_cer = round(cer(ref_text, hyp_text), 4)
        sample_wer = round(wer(ref_text, hyp_text), 4)
        text_pairs.append((ref_text, hyp_text))
        confidences.append(extracted["mean_confidence"])

        expected_entities = {k: str(v) for k, v in item.get("entities", {}).items()}
        predicted_entities = extracted["entities"]
        field_mismatches: list[dict[str, Any]] = []
        for key in sorted(set(expected_entities) | set(predicted_entities)):
            exp_val = str(expected_entities.get(key, ""))
            pred_val = str(predicted_entities.get(key, ""))
            if _normalize_entity(key, exp_val) != _normalize_entity(key, pred_val):
                field_mismatches.append({"entity": key, "expected": exp_val, "predicted": pred_val})

        if sample_cer > 0.0 or field_mismatches:
            dataset_errors.append(
                {
                    "id": item["id"],
                    "image": item["image"],
                    "cer": sample_cer,
                    "wer": sample_wer,
                    "mean_confidence": extracted["mean_confidence"],
                    "expected_text": ref_text if sample_cer > 0.0 else None,
                    "predicted_text": hyp_text if sample_cer > 0.0 else None,
                    "field_mismatches": field_mismatches,
                }
            )

        records.append(
            {
                "id": item["id"],
                "image": item["image"],
                "cer": sample_cer,
                "wer": sample_wer,
                "mean_confidence": extracted["mean_confidence"],
                "word_count": extracted["word_count"],
                "expected_entities": expected_entities,
                "predicted_entities": predicted_entities,
                "field_mismatches": field_mismatches,
            }
        )

    ocr_summary = summarize(text_pairs)
    ner_result = compute_ner_metrics(records)
    offline_metrics, offline_worst = load_offline_report_metrics(reports_dir)
    mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else 0.0

    metrics: dict[str, float] = {
        "ocr_cer": float(ocr_summary["cer"] or 0.0),
        "ocr_wer": float(ocr_summary["wer"] or 0.0),
        "ocr_exact_text": float(ocr_summary["exact"] or 0.0),
        "ocr_mean_confidence": mean_conf,
        **ner_result["aggregates"],
    }
    for entity_name, vals in ner_result["per_entity"].items():
        metrics[f"ner_f1_{entity_name}"] = float(vals["f1"])
    metrics.update(offline_metrics)

    thresholds = {
        "max_cer": max_cer,
        "max_wer": max_wer,
        "min_confidence": min_confidence,
        "min_f1": min_f1,
        "min_exact_match": min_exact_match,
    }
    violations: list[str] = []
    if metrics["ocr_cer"] > max_cer:
        violations.append(f"ocr_cer {metrics['ocr_cer']:.4f} > max_cer {max_cer:.4f}")
    if metrics["ocr_wer"] > max_wer:
        violations.append(f"ocr_wer {metrics['ocr_wer']:.4f} > max_wer {max_wer:.4f}")
    if metrics["ocr_mean_confidence"] < min_confidence:
        violations.append(
            f"ocr_mean_confidence {metrics['ocr_mean_confidence']:.4f} < min_confidence {min_confidence:.4f}"
        )
    if metrics["ner_f1_macro"] < min_f1:
        violations.append(f"ner_f1_macro {metrics['ner_f1_macro']:.4f} < min_f1 {min_f1:.4f}")
    if metrics["ner_exact_match"] < min_exact_match:
        violations.append(f"ner_exact_match {metrics['ner_exact_match']:.4f} < min_exact_match {min_exact_match:.4f}")

    metadata = collect_runtime_metadata()
    generated_at = datetime.now(timezone.utc).isoformat()
    passed = not violations

    summary = {
        "generated_at": generated_at,
        "dataset": str(dataset_path),
        "dataset_name": manifest.get("name", dataset_path.stem),
        "num_samples": len(records),
        "metadata": metadata,
        "metrics": metrics,
        "per_entity": ner_result["per_entity"],
        "thresholds": thresholds,
        "violations": violations,
        "passed": passed,
        "documents": records,
    }
    errors_payload = {
        "generated_at": generated_at,
        "dataset_name": manifest.get("name", dataset_path.stem),
        "total_samples": len(records),
        "samples_with_errors": len(dataset_errors),
        "dataset_errors": dataset_errors,
        "offline_ocr_worst_samples": offline_worst,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "errors_sample.json").write_text(
        json.dumps(errors_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def _ensure_experiment(client: Any, name: str, artifact_dir: Path) -> str:
    exp = client.get_experiment_by_name(name)
    if exp is not None:
        return str(exp.experiment_id)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    return str(client.create_experiment(name=name, artifact_location=artifact_dir.resolve().as_uri()))


def log_to_mlflow(
    summary: dict[str, Any],
    output_dir: Path,
    *,
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT,
) -> str:
    """Log evaluation params, metrics, config.yaml, and JSON artifacts to MLflow."""
    import mlflow
    from mlflow import MlflowClient

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
    art_dir = artifact_dir or (BASE_DIR / "mlruns")
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    exp_id = _ensure_experiment(client, experiment_name, art_dir)

    params: dict[str, str] = {
        **summary["metadata"],
        **_load_yaml_config_summary(),
        "dataset_name": str(summary["dataset_name"]),
        "num_samples": str(summary["num_samples"]),
        "max_cer_threshold": str(summary["thresholds"]["max_cer"]),
        "max_wer_threshold": str(summary["thresholds"]["max_wer"]),
        "min_confidence_threshold": str(summary["thresholds"]["min_confidence"]),
        "min_f1_threshold": str(summary["thresholds"]["min_f1"]),
        "min_exact_match_threshold": str(summary["thresholds"]["min_exact_match"]),
    }

    run_name = f"eval-{summary['dataset_name']}-{'pass' if summary['passed'] else 'fail'}"
    with mlflow.start_run(experiment_id=exp_id, run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in summary["metrics"].items()})
        mlflow.set_tags(
            {
                "pipeline_stage": "ci_evaluation",
                "gate_status": "PASS" if summary["passed"] else "FAIL",
                "doc_types": "invoice,receipt",
                "retrained": "false",
            }
        )
        mlflow.log_artifact(str(output_dir / "eval_summary.json"), artifact_path="evaluation")
        mlflow.log_artifact(str(output_dir / "errors_sample.json"), artifact_path="evaluation")
        if CONFIG_PATH.is_file():
            mlflow.log_artifact(str(CONFIG_PATH), artifact_path="config")
        return str(run.info.run_id)


def _print_report(summary: dict[str, Any], run_id: str | None) -> None:
    m = summary["metrics"]
    t = summary["thresholds"]
    print(f"DocuMind Pipeline Evaluation — {summary['dataset_name']} ({summary['num_samples']} docs)")
    print("=" * 68)
    print(f"  {'Metric':<30} {'Value':>10}   {'Threshold':<18}")
    print("-" * 68)
    print(f"  {'ocr_cer':<30} {m['ocr_cer']:>10.4f}   <= {t['max_cer']:.4f}")
    print(f"  {'ocr_wer':<30} {m['ocr_wer']:>10.4f}   <= {t['max_wer']:.4f}")
    print(f"  {'ocr_mean_confidence':<30} {m['ocr_mean_confidence']:>10.4f}   >= {t['min_confidence']:.4f}")
    print(f"  {'ner_f1_macro':<30} {m['ner_f1_macro']:>10.4f}   >= {t['min_f1']:.4f}")
    print(f"  {'ner_precision':<30} {m['ner_precision']:>10.4f}")
    print(f"  {'ner_recall':<30} {m['ner_recall']:>10.4f}")
    print(f"  {'ner_exact_match':<30} {m['ner_exact_match']:>10.4f}   >= {t['min_exact_match']:.4f}")
    print(f"  {'ner_doc_exact_match':<30} {m['ner_doc_exact_match']:>10.4f}")
    print("-" * 68)
    print("  Per-entity F1:")
    for key, vals in summary["per_entity"].items():
        print(
            f"    {key:<16} P={vals['precision']:.4f}  R={vals['recall']:.4f}  "
            f"F1={vals['f1']:.4f}  EM={vals['exact_match']:.4f}  (n={vals['support']})"
        )
    meta = summary["metadata"]
    print("-" * 68)
    print(f"  Engine: {meta['tesseract_version']} | Python {meta['python_version']} | torch {meta['torch_version']}")
    if run_id:
        print(f"  MLflow run_id: {run_id}")
    print("=" * 68)
    if summary["passed"]:
        print("VERDICT: PASS — all OCR/NLP evaluation thresholds satisfied.")
    else:
        print("VERDICT: FAIL")
        for msg in summary["violations"]:
            print(f"  - {msg}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate DocuMind OCR + rule-based NER and log to MLflow.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to ground_truth.json manifest.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for JSON artifacts.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Directory with offline *_report.json.")
    parser.add_argument("--mlflow-uri", default=None, help="MLflow tracking URI (default sqlite:///mlflow.db).")
    parser.add_argument("--artifact-dir", type=Path, default=None, help="MLflow local artifact root directory.")
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT, help="MLflow experiment name.")
    parser.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging.")
    parser.add_argument("--max-cer", type=float, default=0.15)
    parser.add_argument("--max-wer", type=float, default=0.25)
    parser.add_argument("--min-confidence", type=float, default=0.70)
    parser.add_argument("--min-f1", type=float, default=0.85)
    parser.add_argument("--min-exact-match", type=float, default=0.80)
    args = parser.parse_args(argv)

    summary = evaluate_dataset(
        args.dataset,
        args.output_dir,
        reports_dir=args.reports_dir,
        max_cer=args.max_cer,
        max_wer=args.max_wer,
        min_confidence=args.min_confidence,
        min_f1=args.min_f1,
        min_exact_match=args.min_exact_match,
    )
    run_id = None
    if not args.no_mlflow:
        run_id = log_to_mlflow(
            summary,
            args.output_dir,
            tracking_uri=args.mlflow_uri,
            artifact_dir=args.artifact_dir,
            experiment_name=args.experiment,
        )
    _print_report(summary, run_id)
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())

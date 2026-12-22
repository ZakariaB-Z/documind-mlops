"""STEP 2 (receipts) - train the YOLO receipt detector on data/processed/receipts_yolo  ->  models/receipts_yolo.pt

    python -m documind.training.train_receipts                                  # yolo11s, 100 epochs, imgsz 960, target 0.90
    python -m documind.training.train_receipts --model yolo11m.pt --imgsz 1280 --batch 4   # bigger / more precise (slower)
    python -m documind.training.train_receipts --model yolo11n.pt --epochs 40   # smaller / faster
    python -m documind.training.train_receipts --eval-only                      # re-score models/receipts_yolo.pt on val and test

Needs the extra packages of requirements.txt (Ultralytics + PyTorch). Use a GPU (Colab / Kaggle, or your own);
on a CPU it works but takes hours. Results: reports/receipts_runs/<name>/ (curves, confusion matrix), reports/receipts_report.json
(precision / recall / mAP per class on val AND test), models/receipts_yolo.pt (the best weights).

Epochs: 100 full epochs, early stopping is OFF (patience = 100). `best.pt` is the best epoch, so the extra epochs cannot make the model worse;
they only cost time (the first real run, 45 epochs, took 1.85 h on an RTX 3080 laptop: expect about 4 h for 100). Use --patience 20 to stop early.
Target: after training the val and test scores are compared with --target (default 0.90, on mAP50). The verdict is printed; a miss is never hidden.
If an epoch is slow, open Task Manager > Performance > GPU while it runs: below about 70 %
the GPU waits for the data loader: raise --workers, and run STEP 1 with --max-side 1100 (smaller pictures decode faster).
--fraction 0.3 trains on 30 % of the pictures: use it to compare settings (imgsz, model) in minutes before a full run.

The augmentation is chosen for receipts: no left-right flip (mirrored text is not a receipt), small rotation / perspective
(phone pictures), brightness changes, mosaic switched off for the last epochs.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from ..config import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from ..path_safety import safe_path
from .receipts_eval import found_rates

DATA_YAML = PROCESSED_DIR / "receipts_yolo" / "data.yaml"
RUNS_DIR = REPORTS_DIR / "receipts_runs"
MODEL_OUT = MODELS_DIR / "receipts_yolo.pt"
REPORT_PATH = REPORTS_DIR / "receipts_report.json"

RECEIPT_AUG = dict(
    fliplr=0.0,
    flipud=0.0,
    mosaic=1.0,
    close_mosaic=15,
    degrees=4.0,
    translate=0.08,
    scale=0.35,
    shear=2.0,
    perspective=0.0005,
    hsv_h=0.01,
    hsv_s=0.5,
    hsv_v=0.4,
)
RECEIPT_HINTS = (
    "  1. look at the per-class rows above: item_qty / item_price (tiny boxes) are usually the weakest -> --imgsz 1280 (prepare_receipts --max-side 1400)",
    "  2. a bigger model:  --model yolo11m.pt --imgsz 1280 --batch 4   (batch 2 on 8 GB of GPU memory if it runs out of memory)",
    "  3. more pictures:  python scripts/generate_receipts.py --n 20000 --seed 1   (the labels are exact by construction)",
    "  4. hand-labelled pictures only: python -m documind.training.audit_receipts --split val lists missing / wrong labels",
)
RECEIPT_REACHED = (
    "Careful: val and test come from the same generator as train, so this proves the model learned the generated layouts. "
    "Try real photos (python -m documind.inference.receipts photo.jpg) before trusting it."
)


@dataclass
class Profile:
    """What changes from one document type to another (receipts / cheques ...): paths, defaults, augmentation, hints. The training code is shared."""

    kind: str = "receipts"
    data_yaml: Path = DATA_YAML
    runs_dir: Path = RUNS_DIR
    model_out: Path = MODEL_OUT
    report_path: Path = REPORT_PATH
    model: str = "yolo11s.pt"
    epochs: int = 100
    imgsz: int = 960
    batch: int = 8
    patience: int = 100
    prepare_cmd: str = "python -m documind.data.prepare_receipts"
    imgsz_help: str = "receipts are tall and the boxes are thin: 960 or 1280 beats the default 640"
    aug: dict = field(default_factory=lambda: dict(RECEIPT_AUG))
    hints: tuple = RECEIPT_HINTS
    reached_note: str = RECEIPT_REACHED
    doc: str = __doc__ or ""


def receipts_profile() -> Profile:
    return Profile()


def _yolo():
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("Ultralytics is not installed in this environment. Run:  pip install -r requirements.txt")
    return YOLO


def default_workers() -> int:
    return max(2, min(8, os.cpu_count() or 2))


def train(
    data: Path = DATA_YAML,
    model: str = "yolo11s.pt",
    epochs: int = 100,
    imgsz: int = 960,
    batch: int = 8,
    patience: int = 100,
    name: str = "receipts",
    device=None,
    workers: int | None = None,
    cache=False,
    fraction: float = 1.0,
    time: float | None = None,
    profile: Profile | None = None,
) -> Path:
    """Train and return the path of the best weights."""
    pf = profile or Profile()
    YOLO = _yolo()
    if not Path(data).exists():
        raise SystemExit(f"{data} not found. Run STEP 1 first:  {pf.prepare_cmd}")
    pf.runs_dir.mkdir(parents=True, exist_ok=True)
    if model == "yolo11s.pt" and (MODELS_DIR / "pretrained" / "yolo11s.pt").is_file():
        model = str(MODELS_DIR / "pretrained" / "yolo11s.pt")
    yolo = YOLO(model)
    yolo.train(
        data=str(data),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        device=device,
        workers=workers if workers is not None else default_workers(),
        cache=cache,
        fraction=fraction,
        time=time,
        project=str(pf.runs_dir),
        name=name,
        exist_ok=True,
        seed=0,
        cos_lr=True,
        **pf.aug,
    )
    best = pf.runs_dir / name / "weights" / "best.pt"
    pf.model_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, pf.model_out)
    return pf.model_out


def evaluate(
    weights: Path = MODEL_OUT, data: Path = DATA_YAML, imgsz: int = 960, device=None, profile: Profile | None = None
) -> list[dict]:
    """Score on val and test. `test` was never used for training or for choosing the best epoch: it is the honest number."""
    data_path = safe_path(data)
    YOLO = _yolo()
    yolo = YOLO(str(weights))
    wanted = {s for s in ("val", "test") if f"\n{s}:" in "\n" + data_path.read_text(encoding="utf-8")}
    rows = []
    for split in ("val", "test"):
        if split not in wanted:
            continue
        m = yolo.val(data=str(data_path), split=split, imgsz=imgsz, device=device, plots=False, verbose=False)
        found = found_rates(
            yolo, data_path, split, imgsz, device
        )  # "did it find the field?" (mAP also punishes missing labels)
        rates = [v["found_rate"] for v in found.values() if v.get("found_rate") is not None]
        rows.append(
            {
                "split": split,
                "class": "ALL",
                "precision": float(m.box.mp),
                "recall": float(m.box.mr),
                "mAP50": float(m.box.map50),
                "mAP50-95": float(m.box.map),
                "found_rate": round(sum(rates) / len(rates), 4) if rates else None,
            }
        )
        for i, c in enumerate(m.box.ap_class_index):
            p, r, ap50, ap = m.box.class_result(i)
            rows.append(
                {
                    "split": split,
                    "class": yolo.names[int(c)],
                    "precision": float(p),
                    "recall": float(r),
                    "mAP50": float(ap50),
                    "mAP50-95": float(ap),
                    "found_rate": found.get(yolo.names[int(c)], {}).get("found_rate"),
                }
            )
    report = (profile or Profile()).report_path
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"weights": str(weights), "imgsz": imgsz, "rows": rows}, indent=2), encoding="utf-8")
    return rows


def print_rows(rows: list[dict]) -> None:
    print(f"{'split':6s}{'class':14s}{'precision':>10s}{'recall':>8s}{'mAP50':>8s}{'mAP50-95':>10s}{'found_rate':>12s}")
    for r in rows:
        fr = r.get("found_rate")
        print(
            f"{r['split']:6s}{r['class']:14s}{r['precision']:10.3f}{r['recall']:8.3f}{r['mAP50']:8.3f}{r['mAP50-95']:10.3f}{(f'{fr:12.3f}' if fr is not None else '           -')}"
        )


TARGET = 0.90
METRICS = ("mAP50", "found_rate", "mAP50-95")


def check_target(rows: list[dict], target: float = TARGET, metric: str = "mAP50") -> dict:
    """Compare the ALL rows of val and test with the target. -> {"target", "metric", "reached": bool, "scores": {split: value}, "weakest": {split: (class, value)}}"""
    scores, weakest = {}, {}
    for r in rows:
        v = r.get(metric)
        if v is None:
            continue
        if r["class"] == "ALL":
            scores[r["split"]] = float(v)
        elif r["split"] not in weakest or float(v) < weakest[r["split"]][1]:
            weakest[r["split"]] = (r["class"], float(v))
    return {
        "target": target,
        "metric": metric,
        "reached": bool(scores) and all(v >= target for v in scores.values()),
        "scores": scores,
        "weakest": weakest,
    }


def print_verdict(res: dict, hints: tuple | None = None, reached_note: str | None = None) -> None:
    t, m = res["target"], res["metric"]
    for split, v in res["scores"].items():
        print(f"  {split:5s} {m} = {v:.3f}   {'OK' if v >= t else f'below the target {t:.2f} by {t - v:.3f}'}")
    if res["reached"]:
        print(f"\nTARGET REACHED: {m} >= {t:.2f} on val and test.")
        print(RECEIPT_REACHED if reached_note is None else reached_note)
        return
    print(f"\nTARGET NOT REACHED ({m} >= {t:.2f} on val and test). In order of effect:")
    for h in (RECEIPT_HINTS if hints is None else hints):
        print(h)


def run_cli(pf: Profile) -> None:
    ap = argparse.ArgumentParser(description=pf.doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(pf.data_yaml))
    ap.add_argument(
        "--model",
        default=pf.model,
        help="yolo11n.pt (fastest) / yolo11s.pt / yolo11m.pt (most accurate). Newer families work the same way.",
    )
    ap.add_argument("--epochs", type=int, default=pf.epochs)
    ap.add_argument("--imgsz", type=int, default=pf.imgsz, help=pf.imgsz_help)
    ap.add_argument(
        "--batch", type=int, default=pf.batch, help="lower it on 'CUDA out of memory'; -1 lets Ultralytics choose"
    )
    ap.add_argument(
        "--patience",
        type=int,
        default=pf.patience,
        help="epochs without progress before stopping (= --epochs: never stop early)",
    )
    ap.add_argument("--name", default=pf.kind)
    ap.add_argument("--device", default=None, help="0 (first GPU), cpu ... default: automatic")
    ap.add_argument(
        "--workers", type=int, default=None, help=f"data-loader processes (default: {default_workers()} here)"
    )
    ap.add_argument(
        "--cache",
        default="False",
        choices=["False", "ram", "disk"],
        help="keep decoded pictures in RAM / on disk: faster, needs 8-10 GB",
    )
    ap.add_argument(
        "--fraction", type=float, default=1.0, help="share of the training pictures to use (0.3 = quick comparison run)"
    )
    ap.add_argument("--time", type=float, default=None, help="training budget in HOURS (overrides --epochs)")
    ap.add_argument("--eval-only", action="store_true", help=f"skip training, score {pf.model_out.name}")
    ap.add_argument("--target", type=float, default=TARGET, help="score to reach on val AND test (default 0.90)")
    ap.add_argument("--metric", default="mAP50", choices=METRICS, help="which score the target is checked on")
    a = ap.parse_args()
    data_path = safe_path(a.data)
    if not a.eval_only:
        w = train(
            data_path,
            a.model,
            a.epochs,
            a.imgsz,
            a.batch,
            a.patience,
            a.name,
            a.device,
            a.workers,
            False if a.cache == "False" else a.cache,
            a.fraction,
            a.time,
            profile=pf,
        )
        print(f"\nBest weights saved: {w}")
    rows = evaluate(pf.model_out, data_path, a.imgsz, a.device, profile=pf)
    print_rows(rows)
    for metric in dict.fromkeys([a.metric, "found_rate"]):  # the strict score and the one closer to what the user sees
        print(f"\n--- target check on {metric}")
        print_verdict(check_target(rows, a.target, metric), pf.hints, pf.reached_note)
    print(f"\nReport: {pf.report_path}   curves: {pf.runs_dir / a.name}")


def main() -> None:
    run_cli(Profile())


if __name__ == "__main__":
    main()

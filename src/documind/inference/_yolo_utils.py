"""Shared YOLO weight loading and bounding-box geometry helpers (DRY)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


def load_yolo_weights(
    path: Path,
    train_hint: str,
    missing_pkg_msg: str = "Ultralytics is not installed in this environment. Run:  pip install -r requirements.txt",
) -> Any:
    """Load an Ultralytics YOLO detector from ``path`` with clear diagnostics."""
    resolved = Path(path)
    if not resolved.exists():
        raise SystemExit(f"{resolved} not found. Train it first:  {train_hint}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(missing_pkg_msg) from exc
    return YOLO(str(resolved))


def union_bbox(boxes: Iterable[Sequence[float]]) -> list[float]:
    """Return the tight bounding box ``[x0, y0, x1, y1]`` enclosing ``boxes``."""
    box_list = list(boxes)
    return [
        round(float(v), 1)
        for v in (
            min(b[0] for b in box_list),
            min(b[1] for b in box_list),
            max(b[2] for b in box_list),
            max(b[3] for b in box_list),
        )
    ]


__all__ = ["load_yolo_weights", "union_bbox"]

"""Canonical filesystem path validation helpers for CLI and dataset scripts."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from .config import BASE_DIR, DATA_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DIR, REPORTS_DIR

DEFAULT_SPLITS: tuple[str, ...] = ("train", "val", "test")


def _canonical(path: str | Path) -> Path:
    return Path(os.path.realpath(str(path))).resolve()


def _reject_unsafe_raw(raw: str | Path) -> None:
    text = str(raw)
    if "\x00" in text:
        raise ValueError("Path must not contain NUL bytes.")
    if ".." in Path(text).parts:
        raise ValueError(f"Path traversal segment ('..') is not allowed: {text}")


def allowed_cli_roots() -> tuple[Path, ...]:
    """Return canonical root directories permitted for CLI dataset/output paths."""
    candidates: list[Path] = [
        BASE_DIR,
        DATA_DIR,
        RAW_DIR,
        RAW_DIR.parent,
        PROCESSED_DIR,
        PROCESSED_DIR.parent,
        MODELS_DIR,
        REPORTS_DIR,
        Path.cwd(),
        Path(tempfile.gettempdir()),
    ]
    extra = os.getenv("DOCUMIND_ALLOWED_DIRS", "")
    for entry in extra.split(os.pathsep):
        cleaned = entry.strip()
        if cleaned:
            candidates.append(Path(cleaned))
    seen: dict[str, Path] = {}
    for candidate in candidates:
        resolved = _canonical(candidate)
        seen.setdefault(str(resolved), resolved)
    return tuple(seen.values())


def safe_path(
    raw_path: str | Path,
    *,
    base_dir: Path | None = None,
    allowed_roots: tuple[Path, ...] | None = None,
) -> Path:
    """Resolve and validate ``raw_path`` against ``base_dir`` or allowed project roots."""
    _reject_unsafe_raw(raw_path)
    resolved = _canonical(raw_path)
    if base_dir is not None:
        base = _canonical(base_dir)
        if not resolved.is_relative_to(base):
            raise ValueError(f"Path {resolved} escapes allowed base directory {base}.")
        return resolved
    roots = allowed_roots if allowed_roots is not None else allowed_cli_roots()
    if not any(resolved.is_relative_to(root) for root in roots):
        raise ValueError(
            f"Path {resolved} is outside allowed directories. "
            "Configure DOCUMIND_ALLOWED_DIRS (or DOCUMIND_RAW_DIR / DOCUMIND_PROCESSED_DIR) to permit it."
        )
    return resolved


def safe_child_path(base_dir: str | Path, *parts: str | Path) -> Path:
    """Join ``parts`` beneath canonical ``base_dir`` and reject traversal escapes."""
    base = _canonical(base_dir)
    for part in parts:
        _reject_unsafe_raw(part)
    child = _canonical(base.joinpath(*parts))
    if not child.is_relative_to(base):
        raise ValueError(f"Child path {child} escapes base directory {base}.")
    return child


def validate_split(split: str, allowed: tuple[str, ...] = DEFAULT_SPLITS) -> str:
    """Validate that a dataset split name belongs to the explicit allowlist."""
    if split not in allowed:
        raise ValueError(f"Invalid dataset split {split!r}; expected one of {allowed}.")
    return split

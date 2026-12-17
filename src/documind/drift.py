"""Statistical data and OCR confidence drift calculations (PSI, KS test, Chi2)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import monitoring

NUMERIC_FEATURES = (
    "width",
    "height",
    "aspect_ratio",
    "brightness_mean",
    "contrast_std",
    "blur_laplacian_var",
    "mean_confidence",
    "warning_count",
    "latency_ms",
)
CATEGORICAL_FEATURES = ("doc_type",)


def calculate_psi(reference: np.ndarray | pd.Series, current: np.ndarray | pd.Series, n_bins: int = 10) -> float:
    """Calculate Population Stability Index (PSI < 0.1 ok, 0.1-0.2 investigate, > 0.2 significant)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref[~np.isnan(ref)]
    cur = cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    if np.allclose(ref, ref[0]) and np.allclose(cur, ref[0]):
        return 0.0

    effective_bins = min(n_bins, max(2, min(len(ref), len(cur)) // 10))
    breakpoints = np.quantile(ref, np.linspace(0.0, 1.0, effective_bins + 1))
    breakpoints = np.unique(breakpoints)
    if len(breakpoints) < 2:
        breakpoints = np.array([float(np.min(ref)) - 1e-6, float(np.max(ref)) + 1e-6])
    breakpoints[0] = -np.inf
    breakpoints[-1] = np.inf

    bins_used = len(breakpoints) - 1
    ref_counts = np.histogram(ref, bins=breakpoints)[0]
    cur_counts = np.histogram(cur, bins=breakpoints)[0]

    ref_pct = (ref_counts + 1.0) / (len(ref) + bins_used)
    cur_pct = (cur_counts + 1.0) / (len(cur) + bins_used)
    return float(round(float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct))), 4))


def ks_drift_test(
    reference: np.ndarray | pd.Series, current: np.ndarray | pd.Series, significance: float = 0.05
) -> dict[str, Any]:
    """Two-sample Kolmogorov-Smirnov test for numerical feature drift."""
    from scipy import stats

    ref = pd.Series(reference).dropna().to_numpy(dtype=float)
    cur = pd.Series(current).dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return {"test": "ks", "statistic": 0.0, "p_value": 1.0, "drift_detected": False}
    statistic, p_value = stats.ks_2samp(ref, cur)
    return {
        "test": "ks",
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p_value), 6),
        "drift_detected": bool(p_value < significance),
    }


def chi2_drift_test(reference: pd.Series, current: pd.Series, significance: float = 0.05) -> dict[str, Any]:
    """Chi-squared test for categorical feature frequency shifts."""
    from scipy import stats

    ref = reference.dropna().astype(str)
    cur = current.dropna().astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    if len(categories) < 2 or len(ref) == 0 or len(cur) == 0:
        return {"test": "chi2", "statistic": 0.0, "p_value": 1.0, "drift_detected": False}
    ref_counts = ref.value_counts().reindex(categories, fill_value=0)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0)
    table = np.array([ref_counts.to_numpy(), cur_counts.to_numpy()])
    statistic, p_value, _dof, _expected = stats.chi2_contingency(table)
    return {
        "test": "chi2",
        "statistic": round(float(statistic), 4),
        "p_value": round(float(p_value), 6),
        "drift_detected": bool(p_value < significance),
    }


def compute_drift_summary(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    *,
    psi_threshold: float = 0.2,
    significance: float = 0.05,
    dataset_threshold: float = 0.3,
) -> dict[str, Any]:
    """Compare reference vs. current telemetry DataFrames across numeric and categorical columns."""
    features: dict[str, dict[str, Any]] = {}
    for col in NUMERIC_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_col = pd.to_numeric(reference_df[col], errors="coerce").dropna()
        cur_col = pd.to_numeric(current_df[col], errors="coerce").dropna()
        if ref_col.empty or cur_col.empty:
            continue
        psi = calculate_psi(ref_col, cur_col)
        ks = ks_drift_test(ref_col, cur_col, significance=significance)
        features[col] = {
            "type": "numerical",
            "ref_mean": round(float(ref_col.mean()), 4),
            "cur_mean": round(float(cur_col.mean()), 4),
            "psi": psi,
            "ks_statistic": ks["statistic"],
            "ks_p_value": ks["p_value"],
            "drift_detected": bool(psi > psi_threshold or ks["drift_detected"]),
        }

    for col in CATEGORICAL_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        chi2 = chi2_drift_test(reference_df[col], current_df[col], significance=significance)
        features[col] = {
            "type": "categorical",
            "ref_top": str(reference_df[col].mode().iloc[0]) if not reference_df[col].empty else "",
            "cur_top": str(current_df[col].mode().iloc[0]) if not current_df[col].empty else "",
            "chi2_statistic": chi2["statistic"],
            "chi2_p_value": chi2["p_value"],
            "drift_detected": chi2["drift_detected"],
        }

    drifted = sum(1 for item in features.values() if item["drift_detected"])
    total = len(features)
    drift_score = round(drifted / total, 4) if total else 0.0
    if drift_score > 0.5:
        action = "RETRAIN: Significant drift detected across >50% of monitored features."
    elif drift_score > dataset_threshold:
        action = "INVESTIGATE: Moderate distribution/confidence shift detected (>30% features)."
    elif drift_score > 0.1:
        action = "MONITOR: Minor distribution shift detected; keep tracking."
    else:
        action = "OK: No significant drift detected."

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference_rows": int(len(reference_df)),
        "current_rows": int(len(current_df)),
        "drifted_features": drifted,
        "total_features": total,
        "drift_score": drift_score,
        "drift_detected": bool(drift_score > dataset_threshold),
        "recommended_action": action,
        "features": features,
    }


def load_jsonl(path: Path) -> pd.DataFrame:
    """Load newline-delimited JSON telemetry into a DataFrame."""
    if not path.is_file():
        return pd.DataFrame()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return pd.DataFrame(records)


def evaluate_current_drift(
    telemetry_file: Path | None = None,
    *,
    min_rows: int = 20,
    psi_threshold: float = 0.2,
    significance: float = 0.05,
    dataset_threshold: float = 0.3,
) -> dict[str, Any]:
    """Evaluate drift on recent telemetry by splitting baseline and recent windows."""
    path = telemetry_file or monitoring.telemetry_path()
    df = load_jsonl(path)
    if len(df) < min_rows:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "overall_status": "insufficient_data",
            "reference_rows": 0,
            "current_rows": int(len(df)),
            "min_rows_required": int(min_rows),
            "drifted_features": 0,
            "total_features": 0,
            "drift_score": 0.0,
            "drift_detected": False,
            "recommended_action": f"COLLECT: Need at least {min_rows} telemetry records (have {len(df)}).",
            "features": {},
        }

    mid = len(df) // 2
    ref_df = df.iloc[:mid].reset_index(drop=True)
    cur_df = df.iloc[mid:].reset_index(drop=True)
    summary = compute_drift_summary(
        ref_df,
        cur_df,
        psi_threshold=psi_threshold,
        significance=significance,
        dataset_threshold=dataset_threshold,
    )
    if summary["drift_score"] > 0.5:
        overall_status = "critical"
    elif summary["drift_detected"]:
        overall_status = "warning"
    else:
        overall_status = "ok"
    return {"overall_status": overall_status, **summary}

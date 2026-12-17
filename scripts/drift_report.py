"""Statistical data & OCR confidence drift analysis (PSI, KS test, Chi2) + HTML report."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from documind.config import DATA_DIR, REPORTS_DIR
from documind.drift import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    calculate_psi,
    chi2_drift_test,
    compute_drift_summary,
    ks_drift_test,
    load_jsonl,
)

__all__ = [
    "CATEGORICAL_FEATURES",
    "NUMERIC_FEATURES",
    "calculate_psi",
    "chi2_drift_test",
    "compute_drift_summary",
    "generate_drift_report",
    "ks_drift_test",
    "load_jsonl",
    "main",
]


def _render_html(summary: dict[str, Any]) -> str:
    status_badge = "DRIFT DETECTED" if summary["drift_detected"] else "HEALTHY"
    status_color = "#b91c1c" if summary["drift_detected"] else "#15803d"
    rows_html = []
    for name, info in summary["features"].items():
        badge_bg = "#fee2e2" if info["drift_detected"] else "#dcfce7"
        badge_fg = "#991b1b" if info["drift_detected"] else "#166534"
        flag = "DRIFT" if info["drift_detected"] else "OK"
        if info["type"] == "numerical":
            detail = f"PSI={info['psi']:.4f} | KS p={info['ks_p_value']:.4g}"
            means = f"{info['ref_mean']:.2f} &rarr; {info['cur_mean']:.2f}"
        else:
            detail = f"Chi2={info['chi2_statistic']:.3f} | p={info['chi2_p_value']:.4g}"
            means = f"{html.escape(info['ref_top'])} &rarr; {html.escape(info['cur_top'])}"
        rows_html.append(
            f"<tr><td><code>{html.escape(name)}</code></td><td>{info['type']}</td>"
            f"<td>{means}</td><td>{detail}</td>"
            f"<td><span style='background:{badge_bg};color:{badge_fg};padding:2px 8px;border-radius:999px;"
            f"font-weight:600;font-size:12px'>{flag}</span></td></tr>"
        )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>DocuMind Drift Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 32px; color: #1f2937; background: #f8fafc; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 24px; max-width: 980px; }}
  h1 {{ margin-top: 0; font-size: 22px; }}
  .meta {{ display: flex; gap: 24px; margin: 16px 0; flex-wrap: wrap; }}
  .kpi {{ background: #f1f5f9; padding: 10px 16px; border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #fff; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 10px 12px; text-align: left; font-size: 14px; }}
  th {{ background: #f8fafc; color: #475569; }}
</style>
</head>
<body>
  <div class="card">
    <h1>DocuMind Input &amp; Confidence Drift Report</h1>
    <p><strong style="color:{status_color}">{status_badge}</strong> &mdash; {html.escape(summary["recommended_action"])}</p>
    <div class="meta">
      <div class="kpi"><strong>Reference rows:</strong> {summary["reference_rows"]}</div>
      <div class="kpi"><strong>Current rows:</strong> {summary["current_rows"]}</div>
      <div class="kpi"><strong>Drifted features:</strong> {summary["drifted_features"]} / {summary["total_features"]}</div>
      <div class="kpi"><strong>Drift score:</strong> {summary["drift_score"]:.2%}</div>
    </div>
    <table>
      <thead>
        <tr><th>Feature</th><th>Type</th><th>Reference &rarr; Current</th><th>Test Details</th><th>Status</th></tr>
      </thead>
      <tbody>
        {"".join(rows_html)}
      </tbody>
    </table>
    <p style="margin-top:16px;font-size:12px;color:#64748b">Generated at {html.escape(summary["generated_at"])} using PSI + Scipy KS / Chi2 statistical checks.</p>
  </div>
</body>
</html>
"""


def generate_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute PSI/KS/Chi2 drift summary and write JSON + HTML reports into ``out_dir``."""
    target_dir = out_dir or (REPORTS_DIR / "drift")
    target_dir.mkdir(parents=True, exist_ok=True)
    summary = compute_drift_summary(reference_df, current_df)
    summary["html_path"] = str(target_dir / "drift_report.html")
    summary["summary_path"] = str(target_dir / "drift_summary.json")
    (target_dir / "drift_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (target_dir / "drift_report.html").write_text(_render_html(summary), encoding="utf-8")
    return summary


def _demo_frames(n: int = 200) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(7)
    doc_types = ("invoice", "receipt", "cheque", "contract")
    ref = pd.DataFrame(
        {
            "doc_type": rng.choice(doc_types, size=n, p=[0.35, 0.30, 0.20, 0.15]),
            "width": rng.normal(1100, 120, size=n).clip(400, 2400).round(0),
            "height": rng.normal(1450, 160, size=n).clip(350, 3200).round(0),
            "aspect_ratio": rng.normal(1.32, 0.25, size=n).clip(0.4, 2.5).round(3),
            "brightness_mean": rng.normal(225.0, 8.0, size=n).clip(50, 255).round(2),
            "contrast_std": rng.normal(48.0, 5.0, size=n).clip(5, 110).round(2),
            "blur_laplacian_var": rng.normal(620.0, 80.0, size=n).clip(20, 2000).round(2),
            "mean_confidence": rng.normal(0.91, 0.03, size=n).clip(0.3, 0.99).round(4),
            "warning_count": rng.poisson(0.2, size=n),
            "latency_ms": rng.normal(950.0, 180.0, size=n).clip(80, 5000).round(0),
        }
    )
    cur = pd.DataFrame(
        {
            "doc_type": rng.choice(doc_types, size=n, p=[0.35, 0.30, 0.20, 0.15]),
            "width": rng.normal(1090, 130, size=n).clip(400, 2400).round(0),
            "height": rng.normal(1440, 165, size=n).clip(350, 3200).round(0),
            "aspect_ratio": rng.normal(1.32, 0.25, size=n).clip(0.4, 2.5).round(3),
            "brightness_mean": rng.normal(223.0, 9.0, size=n).clip(50, 255).round(2),
            "contrast_std": rng.normal(47.0, 5.5, size=n).clip(5, 110).round(2),
            "blur_laplacian_var": rng.normal(595.0, 85.0, size=n).clip(20, 2000).round(2),
            "mean_confidence": rng.normal(0.90, 0.035, size=n).clip(0.3, 0.99).round(4),
            "warning_count": rng.poisson(0.25, size=n),
            "latency_ms": rng.normal(980.0, 190.0, size=n).clip(80, 5000).round(0),
        }
    )
    return ref, cur


def main() -> None:
    default_telemetry = DATA_DIR / "monitoring" / "inference_telemetry.jsonl"
    parser = argparse.ArgumentParser(description="Generate HTML/JSON drift report from DocuMind inference telemetry.")
    parser.add_argument("--reference", type=Path, default=None, help="Path to reference telemetry JSONL")
    parser.add_argument("--current", type=Path, default=default_telemetry, help="Path to current telemetry JSONL")
    parser.add_argument(
        "--out-dir", type=Path, default=REPORTS_DIR / "drift", help="Output directory for drift artifacts"
    )
    parser.add_argument("--demo", action="store_true", help="Force synthetic demo baseline vs. current window")
    args = parser.parse_args()

    if args.demo:
        ref_df, cur_df = _demo_frames()
    else:
        cur_all = load_jsonl(args.current)
        if args.reference is not None:
            ref_df = load_jsonl(args.reference)
            cur_df = cur_all
        elif len(cur_all) >= 20:
            mid = len(cur_all) // 2
            ref_df, cur_df = cur_all.iloc[:mid].reset_index(drop=True), cur_all.iloc[mid:].reset_index(drop=True)
        else:
            ref_df, cur_df = _demo_frames()

    summary = generate_drift_report(ref_df, cur_df, args.out_dir)
    print(
        f"Drift report generated: {summary['html_path']} "
        f"(drifted={summary['drifted_features']}/{summary['total_features']}, "
        f"score={summary['drift_score']:.2%}, action={summary['recommended_action']})"
    )


if __name__ == "__main__":
    main()

"""Parse a JMeter CSV (.jtl) result file and enforce OCR SLA thresholds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

REQUIRED_COLUMNS = ("timeStamp", "elapsed", "label", "success")


def percentile(values: list[float], pct: float) -> float:
    """Compute a linearly interpolated percentile (0..100) from a non-empty list."""
    if not values:
        raise ValueError("Cannot compute percentile of an empty list.")
    if not 0.0 <= pct <= 100.0:
        raise ValueError(f"Percentile must be between 0 and 100, got {pct}.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] + frac * (ordered[hi] - ordered[lo]))


def parse_jtl(jtl_path: Path, label: str | None = None) -> list[dict[str, object]]:
    """Load JMeter CSV samples, optionally filtering by exact sampler label."""
    if not jtl_path.is_file():
        raise ValueError(f"JTL file not found: {jtl_path}")
    text = jtl_path.read_text(encoding="utf-8-sig")
    if not text.strip():
        raise ValueError(f"JTL file is empty: {jtl_path}")

    reader = csv.DictReader(text.splitlines())
    if reader.fieldnames is None:
        raise ValueError(f"JTL file is missing CSV header row: {jtl_path}")
    missing = [col for col in REQUIRED_COLUMNS if col not in reader.fieldnames]
    if missing:
        raise ValueError(f"JTL file is missing required columns {missing}: {jtl_path}")

    samples: list[dict[str, object]] = []
    for row_num, row in enumerate(reader, start=2):
        row_label = (row.get("label") or "").strip()
        if label is not None and row_label != label:
            continue
        try:
            timestamp_ms = float(row["timeStamp"])
            elapsed_ms = float(row["elapsed"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid numeric value at CSV line {row_num}: {exc}") from exc
        if elapsed_ms < 0:
            raise ValueError(f"Negative elapsed latency at CSV line {row_num}: {elapsed_ms}")
        raw_success = (row.get("success") or "").strip().lower()
        if raw_success not in ("true", "false"):
            raise ValueError(f"Invalid success boolean at CSV line {row_num}: {row.get('success')!r}")
        samples.append(
            {
                "timeStamp": timestamp_ms,
                "elapsed": elapsed_ms,
                "label": row_label,
                "success": raw_success == "true",
                "responseCode": (row.get("responseCode") or "").strip(),
            }
        )
    if not samples:
        target = f" for label {label!r}" if label is not None else ""
        raise ValueError(f"No samples found{target} in {jtl_path}")
    return samples


def summarize_samples(samples: list[dict[str, object]]) -> dict[str, float | int]:
    """Compute count, error rate, latency percentiles (ms), and throughput (req/s)."""
    if not samples:
        raise ValueError("Cannot summarize an empty list of samples.")
    latencies = [float(s["elapsed"]) for s in samples]
    starts = [float(s["timeStamp"]) for s in samples]
    ends = [float(s["timeStamp"]) + float(s["elapsed"]) for s in samples]
    total = len(samples)
    passed = sum(1 for s in samples if bool(s["success"]))
    failed = total - passed
    span_s = max((max(ends) - min(starts)) / 1000.0, 0.001)
    return {
        "count": total,
        "passed": passed,
        "failed": failed,
        "error_rate_pct": round((failed / total) * 100.0, 2),
        "avg_ms": round(sum(latencies) / total, 2),
        "min_ms": round(min(latencies), 2),
        "max_ms": round(max(latencies), 2),
        "p50_ms": round(percentile(latencies, 50.0), 2),
        "p90_ms": round(percentile(latencies, 90.0), 2),
        "p95_ms": round(percentile(latencies, 95.0), 2),
        "p99_ms": round(percentile(latencies, 99.0), 2),
        "duration_s": round(span_s, 2),
        "throughput_rps": round(total / span_s, 3),
    }


def evaluate_thresholds(
    summary: dict[str, float | int],
    *,
    max_error_rate: float = 5.0,
    max_p95_ms: float = 5000.0,
    min_samples: int = 20,
) -> list[str]:
    """Return human-readable SLA violations (empty list means PASS)."""
    violations: list[str] = []
    count = int(summary["count"])
    error_rate = float(summary["error_rate_pct"])
    p95_ms = float(summary["p95_ms"])
    if count < min_samples:
        violations.append(f"Sample count {count} < required minimum {min_samples}")
    if error_rate > max_error_rate:
        violations.append(f"Error rate {error_rate:.2f}% > maximum {max_error_rate:.2f}%")
    if p95_ms > max_p95_ms:
        violations.append(f"p95 latency {p95_ms:.2f} ms > maximum {max_p95_ms:.2f} ms")
    return violations


def format_report(
    summary: dict[str, float | int],
    violations: list[str],
    *,
    jtl_path: Path,
    label: str | None,
    max_error_rate: float,
    max_p95_ms: float,
    min_samples: int,
) -> str:
    """Format a readable CLI summary table and PASS/FAIL verdict."""
    scope = label if label is not None else "ALL samplers"
    lines = [
        f"DocuMind JMeter SLA Check — {jtl_path} ({scope})",
        "=" * 64,
        f"  {'Metric':<24} {'Value':>16}   {'Threshold':<18}",
        "-" * 64,
        f"  {'Samples (count)':<24} {summary['count']:>16}   >= {min_samples}",
        f"  {'Passed / Failed':<24} {str(summary['passed']) + ' / ' + str(summary['failed']):>16}",
        f"  {'Error rate (%)':<24} {summary['error_rate_pct']:>15.2f}%   <= {max_error_rate:.2f}%",
        f"  {'Avg latency (ms)':<24} {summary['avg_ms']:>16.2f}",
        f"  {'Min / Max (ms)':<24} {str(summary['min_ms']) + ' / ' + str(summary['max_ms']):>16}",
        f"  {'p50 latency (ms)':<24} {summary['p50_ms']:>16.2f}",
        f"  {'p90 latency (ms)':<24} {summary['p90_ms']:>16.2f}",
        f"  {'p95 latency (ms)':<24} {summary['p95_ms']:>16.2f}   <= {max_p95_ms:.2f} ms",
        f"  {'p99 latency (ms)':<24} {summary['p99_ms']:>16.2f}",
        f"  {'Duration (s)':<24} {summary['duration_s']:>16.2f}",
        f"  {'Throughput (req/s)':<24} {summary['throughput_rps']:>16.3f}",
        "=" * 64,
    ]
    if violations:
        lines.append("VERDICT: FAIL")
        for msg in violations:
            lines.append(f"  - {msg}")
    else:
        lines.append("VERDICT: PASS — all OCR SLA thresholds satisfied.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate JMeter CSV (.jtl) results against DocuMind OCR thresholds.")
    parser.add_argument("jtl_path", type=Path, help="Path to the JMeter CSV results (.jtl) file.")
    parser.add_argument("--max-error-rate", type=float, default=5.0, help="Maximum allowed error rate in %%.")
    parser.add_argument("--max-p95-ms", type=float, default=5000.0, help="Maximum allowed p95 latency in ms.")
    parser.add_argument("--min-samples", type=int, default=20, help="Minimum required sample count.")
    parser.add_argument("--label", default=None, help="Filter samples by exact JMeter sampler label.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to save JSON summary.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        samples = parse_jtl(args.jtl_path, label=args.label)
        summary = summarize_samples(samples)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    violations = evaluate_thresholds(
        summary,
        max_error_rate=args.max_error_rate,
        max_p95_ms=args.max_p95_ms,
        min_samples=args.min_samples,
    )
    print(
        format_report(
            summary,
            violations,
            jtl_path=args.jtl_path,
            label=args.label,
            max_error_rate=args.max_error_rate,
            max_p95_ms=args.max_p95_ms,
            min_samples=args.min_samples,
        )
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "jtl_path": str(args.jtl_path),
                    "label": args.label,
                    "summary": summary,
                    "thresholds": {
                        "max_error_rate": args.max_error_rate,
                        "max_p95_ms": args.max_p95_ms,
                        "min_samples": args.min_samples,
                    },
                    "violations": violations,
                    "passed": not violations,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 1 if violations else 0


if __name__ == "__main__":
    raise SystemExit(main())

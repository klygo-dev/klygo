"""Structured logging and JSON/CSV/Markdown/chart report generation."""

from __future__ import annotations

import csv
import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List


def log_event(marker: str, model_id: str, description: str) -> None:
    """Emit structured non-timed log line: ``[HH:MM:SS] [MARK] model | description``."""
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    tag = marker.upper()[:4].ljust(4)
    print(f"[{ts}] [{tag}] {model_id} | {description}", flush=True)


def _safe_id(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def write_detail_report(output_dir: Path, record: Dict[str, Any]) -> Path:
    details_dir = output_dir / "details"
    details_dir.mkdir(parents=True, exist_ok=True)
    path = details_dir / f"{_safe_id(record['model_id'])}.json"
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def _flatten_row(r: Dict[str, Any]) -> Dict[str, Any]:
    final_stats = r.get("confirmation") or r.get("initial") or {}
    orig = final_stats.get("origin", {})
    raw = final_stats.get("raw", {})
    return {
        "model_id": r.get("model_id"),
        "backend": r.get("backend"),
        "status": r.get("status"),
        "classification": r.get("classification"),
        "requested_device": r.get("requested_device"),
        "requested_dtype": r.get("requested_dtype"),
        "actual_dtype": r.get("actual_dtype"),
        "origin_mean_ms": orig.get("mean_ms"),
        "raw_mean_ms": raw.get("mean_ms"),
        "origin_p95_ms": orig.get("p95_ms"),
        "raw_p95_ms": raw.get("p95_ms"),
        "origin_fps": orig.get("fps"),
        "raw_fps": raw.get("fps"),
        "abs_overhead_ms": final_stats.get("abs_overhead_ms"),
        "overhead_pct": final_stats.get("overhead_pct"),
        "raw_efficiency_pct": final_stats.get("raw_efficiency_pct"),
        "stability": final_stats.get("stability"),
        "stability_range_pp": final_stats.get("stability_range_pp"),
        "confirmation_ran": r.get("confirmation") is not None,
        "parity_ok": r.get("parity", {}).get("ok") if isinstance(r.get("parity"), dict) else None,
        "reason": r.get("reason"),
    }


def write_all_reports(output_dir: Path, records: List[Dict[str, Any]]) -> Dict[str, Path]:
    """Write ``summary.json``, ``summary.csv``, ``REPORT.md``, and ``overhead_chart.png``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    flat_rows = [_flatten_row(r) for r in records]

    summary_json = output_dir / "summary.json"
    summary_json.write_text(json.dumps({"results": flat_rows}, indent=2), encoding="utf-8")

    summary_csv = output_dir / "summary.csv"
    fieldnames = list(_flatten_row({}).keys())
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(flat_rows)

    lines = [
        "# Origin vs Raw Benchmark Report (Origin-Raw Standard v1)",
        "",
        "| Model | Status | Class | Dtype (Req / Act) | Origin (ms) | Raw (ms) | Overhead Δ | Stability | Reason |",
        "|---|---|---|---|---:|---:|---:|---|---|",
    ]
    for row in flat_rows:
        dtype_cell = f"{row['requested_dtype']} / {row['actual_dtype'] or '-'}"
        o_ms = f"{row['origin_mean_ms']:.3f}" if row["origin_mean_ms"] is not None else "-"
        r_ms = f"{row['raw_mean_ms']:.3f}" if row["raw_mean_ms"] is not None else "-"
        ov = f"{row['overhead_pct']:+.2f}%" if row["overhead_pct"] is not None else "-"
        stab = f"{row['stability']} ({row['stability_range_pp']} pp)" if row["stability"] else "-"
        lines.append(
            f"| `{row['model_id']}` | `{row['status']}` | `{row['classification'] or '-'}` | "
            f"`{dtype_cell}` | {o_ms} | {r_ms} | {ov} | {stab} | {row['reason'] or '-'} |"
        )

    report_md = output_dir / "REPORT.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    chart_path = output_dir / "overhead_chart.png"
    valid_rows = [row for row in flat_rows if row["status"] == "VALID" and row["overhead_pct"] is not None]
    if valid_rows:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt

        names = [row["model_id"] for row in valid_rows]
        deltas = [float(row["overhead_pct"]) for row in valid_rows]
        fig, ax = plt.subplots(figsize=(10, max(3.5, 0.5 * len(names))))
        ax.axvspan(-5.0, 5.0, color="#d4edda", alpha=0.6, label="±5% EQUIVALENT")
        ax.axvspan(-10.0, -5.0, color="#fff3cd", alpha=0.5)
        ax.axvspan(5.0, 10.0, color="#fff3cd", alpha=0.5, label="±10% SLOWER/FASTER")
        ax.axvline(0.0, color="#333333", linewidth=0.9)
        y = list(range(len(names)))
        ax.barh(y, deltas, color="#228be6")
        ax.set_yticks(y)
        ax.set_yticklabels(names)
        ax.set_xlabel("Relative Overhead Δ (%) [100 * (Raw/Origin - 1)]")
        ax.set_title("Origin vs Raw Standard v1 Overhead (Batch 1)")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(chart_path, dpi=150)
        plt.close(fig)

    return {
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "report_md": report_md,
        "chart_png": chart_path,
    }

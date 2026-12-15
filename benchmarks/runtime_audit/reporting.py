"""Reporting helpers for Runtime Compatibility Audit (JSON, CSV, Markdown matrices)."""

from __future__ import annotations

import csv
import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List

from .classifier import compute_coverage


CSV_COLUMNS = [
    "model_id",
    "detector",
    "backend",
    "engine",
    "case_id",
    "axis",
    "requested_device",
    "requested_dtype",
    "requested_device_map",
    "effective_device",
    "effective_dtype",
    "effective_policy",
    "mode",
    "execution",
    "origin_status",
    "klygo_status",
    "status",
    "error",
    "tested_at",
]


def log_audit(idx: int, total: int, status: str, model_id: str, case_id: str, reason: str = "") -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    suffix = f" | {reason}" if reason else ""
    print(f"[{ts}] [{idx}/{total}] [{status:11s}] {model_id} | {case_id}{suffix}", flush=True)


def write_inventory_reports(output_dir: Path, inventory: List[Dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")

    lines = [
        "# Klygo Model Registry Inventory",
        "",
        f"Total concrete models: **{len(inventory)}** across **{len({x['detector_class'] for x in inventory})}** detector classes.",
        "",
        "| Detector Class | Model ID | Backend | Profile | Device Map | Keras | Prompt |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in inventory:
        lines.append(
            f"| `{item['detector_class']}` | `{item['model_id']}` | {item['backend']} | "
            f"`{item['environment_profile']}` | {item['supports_device_map']} | {item['is_keras']} | "
            f"{item['default_prompt'] or '-'} |"
        )
    (output_dir / "inventory.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit_reports(output_dir: Path, records: List[Dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    coverage = compute_coverage(records)

    payload = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "coverage": coverage,
        "results": records,
    }
    (output_dir / "audit_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (output_dir / "audit_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for rec in records:
            req = rec.get("requested_runtime") or {}
            eff = rec.get("effective_runtime") or {}
            writer.writerow({
                "model_id": rec.get("model_id"),
                "detector": rec.get("detector"),
                "backend": rec.get("backend"),
                "engine": req.get("engine") or eff.get("engine") or "",
                "case_id": rec.get("case_id"),
                "axis": rec.get("axis"),
                "requested_device": req.get("device"),
                "requested_dtype": req.get("dtype"),
                "requested_device_map": req.get("device_map"),
                "effective_device": eff.get("device"),
                "effective_dtype": eff.get("dtype"),
                "effective_policy": eff.get("policy"),
                "mode": rec.get("mode"),
                "execution": rec.get("execution"),
                "origin_status": rec.get("origin_status"),
                "klygo_status": rec.get("klygo_status"),
                "status": rec.get("status"),
                "error": (rec.get("error") or "")[:300],
                "tested_at": rec.get("tested_at"),
            })

    _write_compatibility_markdown(output_dir / "compatibility_matrix.md", records, coverage)


def _write_compatibility_markdown(path: Path, records: List[Dict[str, Any]], coverage: Dict[str, Any]) -> None:
    by_model: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for rec in records:
        by_model.setdefault(rec["model_id"], {})[rec["case_id"]] = rec

    cov_str = f"{coverage['coverage_pct']}%" if coverage["coverage_pct"] is not None else "N/A"
    c = coverage["counts"]
    lines = [
        "# Klygo Runtime Compatibility Matrix",
        "",
        "## Coverage Summary",
        "",
        f"- **Verified Native-Supported Coverage:** `{coverage['klygo_pass']} / {coverage['native_supported_verified']}` (**{cov_str}**)",
        f"- **Total Cases:** {coverage['total_cases']}",
        f"- **Breakdown:** `PASS={c['PASS']}`, `FAIL={c['FAIL']}`, `MISSING={c['MISSING']}`, `MISMATCH={c['MISMATCH']}`, `UNSUPPORTED={c['UNSUPPORTED']}`, `REVIEW={c['REVIEW']}`, `SKIP={c['SKIP']}`, `ENV_ERROR={c['ENV_ERROR']}`, `OOM={c['OOM']}`, `TIMEOUT={c['TIMEOUT']}`, `UNKNOWN={c['UNKNOWN']}`",
        "",
        "## Runtime Matrix (Device × Dtype × Policy)",
        "",
        "| Model ID | Default | CPU FP32 | CPU BF16 | CUDA FP32 | CUDA FP16 | CUDA BF16 | Mixed FP16 / dmap |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def _cell(m: Dict[str, Dict[str, Any]], cid: str) -> str:
        r = m.get(cid)
        return f"`{r['status']}`" if r else "-"

    for mid in sorted(by_model):
        m = by_model[mid]
        extra = m.get("policy:cuda+mixed_float16") or m.get("device_map:auto")
        extra_str = f"`{extra['status']}`" if extra else "-"
        lines.append(
            f"| `{mid}` | {_cell(m, 'runtime:default')} | {_cell(m, 'runtime:cpu+float32')} | "
            f"{_cell(m, 'runtime:cpu+bfloat16')} | {_cell(m, 'runtime:cuda+float32')} | "
            f"{_cell(m, 'runtime:cuda+float16')} | {_cell(m, 'runtime:cuda+bfloat16')} | {extra_str} |"
        )

    lines.extend([
        "",
        "## Modes & Execution Matrix",
        "",
        "| Model ID | Managed | Native | Hybrid | Raw | Batch=2 | Stream | Packed |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for mid in sorted(by_model):
        m = by_model[mid]
        lines.append(
            f"| `{mid}` | {_cell(m, 'mode:managed')} | {_cell(m, 'mode:native')} | "
            f"{_cell(m, 'mode:hybrid')} | {_cell(m, 'mode:raw')} | {_cell(m, 'exec:batch2')} | "
            f"{_cell(m, 'exec:stream')} | {_cell(m, 'exec:packed')} |"
        )

    issues = [r for r in records if r.get("status") in ("FAIL", "MISSING", "MISMATCH", "REVIEW", "ENV_ERROR", "OOM", "TIMEOUT")]
    if issues:
        lines.extend([
            "",
            "## Detected Issues & Blockers",
            "",
            "| Model ID | Case ID | Status | Origin | Klygo | Reason / Error |",
            "|---|---|---|---|---|---|",
        ])
        for r in issues:
            err = (r.get("error") or r.get("evidence") or "").replace("\n", " ").replace("|", "/")[:180]
            lines.append(
                f"| `{r['model_id']}` | `{r['case_id']}` | `{r['status']}` | `{r.get('origin_status')}` | `{r.get('klygo_status')}` | {err} |"
            )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

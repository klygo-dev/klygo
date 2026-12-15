"""Timing statistics, symmetric classification, stability, and outcome resolution."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def classify_overhead(delta_pct: float) -> str:
    """Classify relative overhead ``100 * (mean_raw / mean_origin - 1)``."""
    if delta_pct < -10.0:
        return "MUCH_FASTER"
    if delta_pct < -5.0:
        return "FASTER"
    if delta_pct <= 5.0:
        return "EQUIVALENT"
    if delta_pct <= 10.0:
        return "SLOWER"
    return "MUCH_SLOWER"


def _side_metrics(latencies_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=1 if len(arr) > 1 else 0)), 4),
        "fps": round(1000.0 / mean_ms, 2) if mean_ms > 0 else 0.0,
    }


def paired_bootstrap_ci(
    orig_ms: Sequence[float],
    raw_ms: Sequence[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """Exploratory paired bootstrap 95% CI on relative overhead percentage."""
    if len(orig_ms) != len(raw_ms) or not orig_ms:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    n = len(orig_ms)
    orig_arr = np.asarray(orig_ms, dtype=np.float64)
    raw_arr = np.asarray(raw_ms, dtype=np.float64)
    overheads = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mo = float(orig_arr[idx].mean())
        mr = float(raw_arr[idx].mean())
        overheads[i] = 100.0 * (mr / mo - 1.0)
    lo, hi = np.percentile(overheads, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2)


def summarize_timings(
    orig_ns_by_repeat: Sequence[Sequence[int]],
    raw_ns_by_repeat: Sequence[Sequence[int]],
    *,
    seed: int = 42,
) -> Dict[str, Any]:
    """Summarize per-image timings across repeats."""
    if len(orig_ns_by_repeat) != len(raw_ns_by_repeat) or not orig_ns_by_repeat:
        raise ValueError("Repeats mismatch or empty timings")

    orig_all_ms: List[float] = []
    raw_all_ms: List[float] = []
    repeat_summaries: List[Dict[str, Any]] = []
    repeat_overheads: List[float] = []
    repeat_classes: List[str] = []

    for rep_idx, (o_ns, r_ns) in enumerate(zip(orig_ns_by_repeat, raw_ns_by_repeat)):
        if len(o_ns) != len(r_ns) or not o_ns:
            raise ValueError(f"Repeat {rep_idx} image count mismatch")
        o_ms = [v / 1_000_000.0 for v in o_ns]
        r_ms = [v / 1_000_000.0 for v in r_ns]
        orig_all_ms.extend(o_ms)
        raw_all_ms.extend(r_ms)
        mean_o = float(np.mean(o_ms))
        mean_r = float(np.mean(r_ms))
        delta_pct = 100.0 * (mean_r / mean_o - 1.0)
        cls = classify_overhead(delta_pct)
        repeat_overheads.append(round(delta_pct, 2))
        repeat_classes.append(cls)
        repeat_summaries.append({
            "repeat": rep_idx,
            "origin_mean_ms": round(mean_o, 4),
            "raw_mean_ms": round(mean_r, 4),
            "overhead_pct": round(delta_pct, 2),
            "classification": cls,
        })

    orig_stats = _side_metrics(orig_all_ms)
    raw_stats = _side_metrics(raw_all_ms)
    overall_delta = 100.0 * (raw_stats["mean_ms"] / orig_stats["mean_ms"] - 1.0)
    eff_pct = 100.0 * orig_stats["mean_ms"] / raw_stats["mean_ms"]
    abs_overhead_ms = raw_stats["mean_ms"] - orig_stats["mean_ms"]

    range_pp = float(max(repeat_overheads) - min(repeat_overheads))
    if range_pp <= 3.0:
        stability = "stable"
    elif range_pp <= 5.0:
        stability = "moderate"
    else:
        stability = "unstable"

    ci_lo, ci_hi = paired_bootstrap_ci(orig_all_ms, raw_all_ms, seed=seed)

    return {
        "repeats": len(orig_ns_by_repeat),
        "calls_per_side": len(orig_all_ms),
        "origin": orig_stats,
        "raw": raw_stats,
        "overhead_pct": round(overall_delta, 2),
        "raw_efficiency_pct": round(eff_pct, 2),
        "abs_overhead_ms": round(abs_overhead_ms, 4),
        "classification": classify_overhead(overall_delta),
        "stability": stability,
        "stability_range_pp": round(range_pp, 2),
        "repeat_overheads_pct": repeat_overheads,
        "repeat_classifications": repeat_classes,
        "repeat_summaries": repeat_summaries,
        "ci95_exploratory": [ci_lo, ci_hi],
    }


def needs_confirmation(stats: Dict[str, Any]) -> bool:
    """Return True if Standard v1 requires a single 5-repeat confirmation phase."""
    return (
        abs(float(stats["overhead_pct"])) > 5.0
        or float(stats["stability_range_pp"]) > 5.0
        or len(set(stats["repeat_classifications"])) > 1
    )


def resolve_outcome(
    parity_ok: bool,
    initial_stats: Dict[str, Any],
    confirmation_stats: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Optional[str], str]:
    """Resolve independent (status, classification, reason)."""
    if not parity_ok:
        return ("INVALID", None, "Parity verification failed")

    if confirmation_stats is None:
        return ("VALID", initial_stats["classification"], "Initial measurement equivalent and consistent")

    range_pp = float(confirmation_stats["stability_range_pp"])
    classes = set(confirmation_stats["repeat_classifications"])
    if range_pp > 5.0:
        return (
            "INCONCLUSIVE",
            None,
            f"Confirmation remained unstable (range {range_pp:.2f} pp > 5.0 pp)",
        )
    if len(classes) > 1 and abs(float(confirmation_stats["overhead_pct"])) <= 10.0:
        return (
            "INCONCLUSIVE",
            None,
            f"Confirmation repeat classifications remained inconsistent: {sorted(classes)}",
        )
    return (
        "VALID",
        confirmation_stats["classification"],
        f"Confirmed across 5 repeats (stability={confirmation_stats['stability']}, range={range_pp:.2f} pp)",
    )

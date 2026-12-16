"""Runnable example for reports.aggregate_runs reused across tables, curves, and bars.

Uses synthetic in-memory run fixtures (no training or GPU required).
"""

from klygo import graphics, reports, utils

# Synthetic fixtures for two models (3 seeds for YOLO11n, 1 seed for DETR).
yolo_runs = [
    {
        "source": f"runs/yolo/{seed}",
        "config": {"format": "yolo", "axis": "epoch", "seed": seed},
        "best_epoch": 3,
        "total_time_s": 100.0 + idx * 2.0,
        "best_metrics": {"mAP50-95": 0.64 + idx * 0.01, "mAP50": 0.84 + idx * 0.01},
        "history": {
            "epoch": [1, 2, 3],
            "mAP50-95": [0.45 + idx * 0.01, 0.56 + idx * 0.01, 0.64 + idx * 0.01],
            "mAP50": [0.68 + idx * 0.01, 0.78 + idx * 0.01, 0.84 + idx * 0.01],
        },
    }
    for idx, seed in enumerate((42, 43, 44))
]

detr_single = {
    "source": "runs/detr/42",
    "config": {"format": "transformers", "axis": "epoch", "seed": 42},
    "best_epoch": 3,
    "total_time_s": 140.0,
    "best_metrics": {"mAP50-95": 0.61, "mAP50": 0.81},
    "history": {
        "epoch": [1, 2, 3],
        "mAP50-95": [0.42, 0.53, 0.61],
        "mAP50": [0.65, 0.75, 0.81],
    },
}

# Aggregate once (supports mixing multi-seed lists and single reports)
group = reports.aggregate_runs(
    {"YOLO11n": yolo_runs, "DETR": detr_single},
    metric_names=("mAP50-95", "mAP50"),
)

# Reuse the same aggregate across two tables, mean/per-seed curves, and grouped bars
utils.tabulate(group["table"], title="Model Summary (Synthetic)", show=False)
utils.tabulate(group["per_seed"], title="Per-Seed Runs (Synthetic)", show=False)

graphics.curves(group, metric="mAP50-95", show=False)
graphics.curves(group, metric="mAP50-95", per_seed=True, best_marker=True, show=False)
graphics.curves(group, metric=["mAP50-95", "mAP50"], cols=2, show=False)
graphics.bars(group, metrics=("mAP50-95", "mAP50"), error_bars=True, show=False)
print(group["table"])

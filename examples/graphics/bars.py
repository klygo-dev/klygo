"""Runnable example for graphics.bars (row list, single report, and aggregate)."""

from klygo import graphics, reports

# Legacy list of summary rows
rows = [
    {"strategy": "S1", "mAP50-95_mean": 0.65, "mAP50-95_std": 0.01},
    {"strategy": "S4", "mAP50-95_mean": 0.68, "mAP50-95_std": 0.006},
]
graphics.bars(rows, show=False)

# Direct single report and aggregate_runs() result (synthetic fixtures)
rep = {
    "source": "runs/detr/42",
    "config": {"format": "transformers", "axis": "epoch", "seed": 42},
    "best_epoch": 2,
    "best_metrics": {"val/loss": 0.85, "mAP50-95": 0.62},
    "history": {"epoch": [1, 2], "val/loss": [1.2, 0.85], "mAP50-95": [0.55, 0.62]},
}
graphics.bars(rep, metrics=("val/loss",), show=False)
group = reports.aggregate_runs({"DETR": rep}, metric_names=("mAP50-95",))
graphics.bars(group, metrics=("mAP50-95",), show=False)

"""Runnable example for graphics.curves (legacy grouped mapping & single report)."""

from klygo import graphics

# Legacy grouped mapping
grouped = {
    "groups": {
        "S1": {
            "runs": [],
            "history_mean": {"epoch": [1, 2], "train/box_loss": [1.5, 1.1]},
            "history_std": {"train/box_loss": [0.1, 0.05]},
        }
    }
}
graphics.curves(grouped, metric="box_loss", show=False)

# Single report with multi-metric subplots and best_marker (synthetic fixture)
report = {
    "source": "runs/detr/42",
    "config": {"format": "transformers", "axis": "epoch", "seed": 42},
    "best_epoch": 2,
    "best_metrics": {"val/loss": 0.85},
    "history": {
        "epoch": [1, 2, 3],
        "train/loss": [1.6, 1.0, 0.7],
        "val/loss": [1.4, 0.85, 0.92],
    },
}
graphics.curves(report, metric=["train/loss", "val/loss"], cols=2, best_marker=True, show=False)

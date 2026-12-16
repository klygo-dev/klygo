# `graphics.curves`

```python
graphics.curves(grouped_runs, *, metric='auto', split='train', band=True, per_seed=False, mosaic_marker='auto', title=None, figsize=None, show=True, save_path=None, dpi=300, return_figure=False, rows=None, cols=None, best_marker=False)
```

Plot training or validation loss/metric curves for a single loaded report or grouped runs. Pass a single metric string or a sequence of metric strings to render one metric per subplot with consistent group colors.

```python
from klygo import graphics

# Legacy grouped mapping
grouped = {"groups": {"S1": {"runs": [], "history_mean": {"epoch": [1, 2], "train/box_loss": [1.5, 1.1]}, "history_std": {"train/box_loss": [0.1, 0.05]}}}}
graphics.curves(grouped, metric="box_loss", show=False)

# Single report with multi-metric subplots and selected-checkpoint marker
report = {"source": "runs/detr/42", "config": {"format": "transformers", "axis": "epoch"}, "best_epoch": 2, "best_metrics": {"val/loss": 0.8}, "history": {"epoch": [1, 2], "train/loss": [1.4, 0.9], "val/loss": [1.2, 0.8]}}
graphics.curves(report, metric=["train/loss", "val/loss"], cols=2, best_marker=True, show=False)
```

See [`examples/graphics/curves.py`](../../../examples/graphics/curves.py), [`test/graphics/test_layout_and_charts.py`](../../../test/graphics/test_layout_and_charts.py), and [`test/reports/test_multi_model_comparison.py`](../../../test/reports/test_multi_model_comparison.py).


The default selects a recorded loss/AP metric, not an assumed box loss.
Curves use the group's epoch or step axis; missing values create gaps and single
valid points display a point marker. Epoch and step groups cannot share one plot
without prior conversion. Raw mappings of model names to reports must be passed
through `reports.aggregate_runs(...)` first. `best_marker=True` marks the
selected checkpoint (`best_epoch` or `config["best_step"]`) on single reports,
single-run groups, or `per_seed=True` curves; multi-seed mean curves emit a
warning instead of averaging checkpoints. Automatic mosaic markers apply only to
YOLO epoch logs with the relevant config.

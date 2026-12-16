# `graphics.bars`

```python
graphics.bars(rows, *, metrics=('mAP50-95',), error_bars=True, show_values=None, title=None, figsize=None, show=True, save_path=None, dpi=300, return_figure=False)
```

Plot single-metric bars with optional std error bars or multi-metric grouped bars. Accepts a sequence of summary row dicts, a full `reports.aggregate_runs()` result, or a single loaded report. Pass `show_values=False` to always hide numeric labels above bars, `show_values=True` to force displaying them, or `None` (default) to automatically show them only on single-metric plots with at most 15 items.

```python
from klygo import graphics

rows = [{"strategy": "S1", "mAP50-95_mean": 0.65, "mAP50-95_std": 0.01}, {"strategy": "S4", "mAP50-95_mean": 0.68, "mAP50-95_std": 0.006}]
graphics.bars(rows, show=False)

# Single report directly (reads best_metrics without fake error bars)
report = {"source": "runs/detr/42", "config": {"format": "transformers"}, "best_metrics": {"val/loss": 0.8}, "history": {"epoch": [1, 2], "val/loss": [1.2, 0.8]}}
graphics.bars(report, metrics=("val/loss",), show=False)
```

See [`examples/graphics/bars.py`](../../../examples/graphics/bars.py), [`test/graphics/test_layout_and_charts.py`](../../../test/graphics/test_layout_and_charts.py), and [`test/reports/test_multi_model_comparison.py`](../../../test/reports/test_multi_model_comparison.py).


Missing values produce no bar (`N/A` when value labels are shown), never an
invented zero. Error bars appear only where a recorded standard deviation exists.
For aggregate and single-report inputs, if all requested metrics are absent,
available metric keys are reported before creating a figure.

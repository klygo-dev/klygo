# `reports.aggregate_runs`

```python
reports.aggregate_runs(grouped_runs, *, format='yolo', best='auto', metric_names=('precision', 'recall', 'f1', 'mAP50', 'mAP50-95'), compare_pair=None)
```

Aggregate single or multi-seed training runs into summary tables and epoch/step curves.

```python
from klygo import graphics, reports, utils

run_a = {"config": {"seed": 42}, "best_epoch": 5, "total_time_s": 100.0, "best_metrics": {"mAP50-95": 0.65}, "history": {"epoch": [1], "train/box_loss": [1.0]}}
run_b = {"config": {"seed": 100}, "best_epoch": 5, "total_time_s": 102.0, "best_metrics": {"mAP50-95": 0.67}, "history": {"epoch": [1], "train/box_loss": [0.9]}}
print(reports.aggregate_runs({"S1": [run_a, run_b]})["table"])

# Single-run and mixed single/multi-seed groups are also accepted directly:
group = reports.aggregate_runs({"YOLO11n": [run_a, run_b], "DETR": run_a}, metric_names=("mAP50-95",))
utils.tabulate(group["table"], title="Summary", show=False)
utils.tabulate(group["per_seed"], title="Per-seed", show=False)
graphics.curves(group, metric="train/box_loss", show=False)
graphics.bars(group, metrics=("mAP50-95",), show=False)
```

See [`examples/reports/aggregate_runs.py`](../../../examples/reports/aggregate_runs.py), [`test/reports/test_reports.py`](../../../test/reports/test_reports.py), and [`test/reports/test_multi_model_comparison.py`](../../../test/reports/test_multi_model_comparison.py).


Each group value may be a single loaded report mapping, a single path, a single
`{"source": "run-dir", "format": "transformers"}` descriptor, or a flat sequence
of those items. Nested sequences, empty groups, and malformed mappings are rejected.
Epoch/step histories align by coordinate, not list position. Mixing epoch and
step axes within one group requires an explicit prior conversion.
Statistics use finite observations only. `n_valid` is reported per metric,
`history_n_valid` per point; missing observations never become zero.
Cross-format deltas require identical explicit `config.evaluation_protocol`;
provided dataset fingerprints must agree. Native AP from different recipes is
not automatically a fair comparison.

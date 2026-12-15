# Reporting Policy Reference

Follows [`benchmarks/origin_raw/STANDARD.md`](../../../../benchmarks/origin_raw/STANDARD.md).

- Structured log lines outside timing use `[HH:MM:SS] [MARK] model | description`.
- Save per-model provenance, parity, initial/confirmation stats, bidirectional profiling (when triggered), and all per-image raw timings in `details/<model>.json`.
- Always preserve both initial and confirmation results without dropping unfavorable repeats or selecting best runs.
- Emit consolidated `summary.json`, `summary.csv`, `REPORT.md`, and `overhead_chart.png` (showing the ±5% and ±10% bands from `STANDARD.md`).
- Never modify model weights, algorithms, dataset selection, or precision to alter reported performance.

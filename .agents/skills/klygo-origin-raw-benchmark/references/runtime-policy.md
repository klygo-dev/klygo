# Runtime Policy Reference

Follows [`benchmarks/origin_raw/STANDARD.md`](../../../../benchmarks/origin_raw/STANDARD.md).

- Run each backend in its isolated Klygo environment (`--use-klygo-envs`).
- Propagate `--device` and `--dtype` explicitly across CLI, subprocess arguments, and `models.load(...)`.
- Verify actual runtime parameter/predictor dtype after warmup via `validation.verify_runtime_precision`.
- If a backend does not support the requested precision (e.g., `float16`) or device (e.g., `cuda:0`), record `status="SKIPPED"` with the exact reason — never silently fall back to `float32` or `cpu`.
- Use explicit accelerator synchronization barriers (`origins.sync_device`) before and after every timed call.

# Origin-Raw Standard v2

Compare the SDK directly with `Detector.predict([image], native=True)` on the same model.
Normalize the SDK batch to per-image items for parity checks only. Timing includes
Klygo input handling and output splitting. Keep legacy Raw runs separate.

---

## 1. Benchmark Contract

| Parameter | Standard v2 Value |
|---|---|
| Dataset | Klygo COCO15 (frozen subset of COCO `val2017`) |
| Seed | `42` |
| Device | `cuda:0` (backend-mapped when required) |
| Dtype | `float16` (explicitly propagated; never silently falls back to `float32`) |
| Device Map | `None` |
| Images | `15` (5 difficulty/scale groups × 3 unique images) |
| Batch Size | `1` (per-image latency) |
| Warmup | `10` calls per side (`20` total) outside timing |
| Repeats | `3` repeats × `15` images = `45` timed calls per side (`90` total) |
| Confirmation | Optional reversed-order phase, default `0` repeats |
| Stream | `False` |
| Verbose | `False` |
| Synchronization | Mandatory accelerator barrier before start and after completion |
| Parity | Content-level parity required across all 15 images |
| Environment | Isolated backend venv/runtime (`--use-klygo-envs`) |

## 2. Precision Policy

- `dtype` is forwarded explicitly to `models.load(..., device=device, dtype=dtype)` and subprocess workers.
- Actual runtime precision of parameters/predictor is verified before timing.
- If a backend rejects `float16` or silently falls back to `float32`, the run is recorded as `SKIPPED` with exact reason.

## 3. Timing & Fairness Protocol

1. Validate commit, environment, GPU, dataset manifest SHA-256, and configuration.
2. Load model once outside timing; build shared-model `Origin` runner (`Origin` never invokes Klygo `predict()` or any Klygo Input Hook).
3. Verify output parity across all 15 images outside timing (`parity_ok == False` -> `status = "INVALID"`). Verify prompt/state immutability across runs.
4. Warmup `10` batch-1 calls per side.
5. Measure `15` images × `3` repeats per side using `time.perf_counter_ns()` with mandatory device barriers, alternating `Origin->Native` and `Native->Origin` across repeats and balancing start order across models.
6. Checkpoint at each completed repeat boundary for `--resume` (refuse resume on commit or config mismatch).
7. Record every per-image call (`image_id`, `repeat`, `side`, `order`, `latency_ns`). Never include model loading, downloads, env install, logging, visualization, parity checks, or profiling inside timing.

## 4. Parity Tolerances

- `float16`: `rtol = 1e-2`, `atol = 1e-2`, `box_atol = 2.0`
- `float32`: `rtol = 1e-4`, `atol = 1e-4`, `box_atol = 0.5`
- Checks output count, shape, dtype, class IDs/labels, bounding box coordinates, and scores (including empty outputs).

## 5. Measurements

Report latency, overhead as `100 × (mean_native / mean_origin − 1)`, the paired
bootstrap 95% interval and the range of repeat overheads in percentage points.
The legacy `raw` keys refer to Native in v2. No speed threshold affects status.

`--confirmation-repeats N` adds a reversed-order phase when N is positive.
Both sets of timings are saved. Summary tables use the second phase when present.
`--profile` runs separate profiling after timing.

`VALID` means output parity passed and timing completed. `INVALID` means a parity
or state mismatch. `SKIPPED` and `ERROR` include the reason the run could not finish.

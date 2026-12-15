# Origin-Raw Standard v1

**Baseline Commit:** `39d11152e78596511511b517fedac1efb9dd3b94`  
**Scope:** Independent diagnostic benchmark isolating Klygo dispatch, abstraction, and Input Hook overhead (`Origin` vs `Detector.predict(mode="raw")`). This benchmark is independent of LV1/LV2/LV3 and adds no public API to `klygo.models.benchmark()`.

---

## 1. Benchmark Contract

| Parameter | Standard v1 Value |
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
| Confirmation | `5` additional repeats (`150` timed calls + `20` warmup) at most once |
| Stream | `False` |
| Verbose | `False` |
| Synchronization | Mandatory accelerator barrier before start and after completion |
| Parity | Content-level parity required across all 15 images |
| Environment | Isolated backend venv/runtime (`--use-klygo-envs`) |

## 2. Precision Policy

- `dtype` is forwarded explicitly to `models.load(..., device=device, dtype=dtype)` and subprocess workers.
- Actual runtime precision of parameters/predictor is verified after warmup.
- If a backend rejects `float16` or silently falls back to `float32`, the run is recorded as `SKIPPED` with exact reason.

## 3. Timing & Fairness Protocol

1. Validate commit, environment, GPU, dataset manifest SHA-256, and configuration.
2. Load model once outside timing; build shared-model `Origin` runner (`Origin` never invokes Klygo `predict()` or any Klygo Input Hook).
3. Verify output parity across all 15 images outside timing (`parity_ok == False` -> `status = "INVALID"`). Verify prompt/state immutability across runs.
4. Warmup `10` batch-1 calls per side.
5. Measure `15` images × `3` repeats per side using `time.perf_counter_ns()` with mandatory device barriers, alternating `Origin->Raw` and `Raw->Origin` across repeats and balancing start order across models.
6. Checkpoint at each completed repeat boundary for `--resume` (refuse resume on commit or config mismatch).
7. Record every per-image call (`image_id`, `repeat`, `side`, `order`, `latency_ns`). Never include model loading, downloads, env install, logging, visualization, parity checks, or profiling inside timing.

## 4. Parity Tolerances

- `float16`: `rtol = 1e-2`, `atol = 1e-2`, `box_atol = 2.0`
- `float32`: `rtol = 1e-4`, `atol = 1e-4`, `box_atol = 0.5`
- Checks output count, shape, dtype, class IDs/labels, bounding box coordinates, and scores (including empty outputs).

## 5. Metrics & Symmetric Classification

```text
overhead_pct       = 100 * (mean_raw_ms / mean_origin_ms - 1)
raw_efficiency_pct = 100 * mean_origin_ms / mean_raw_ms
fps                = 1000 / mean_latency_ms
```

| Overhead Δ | Classification |
|---|---|
| `Δ < -10%` | `MUCH_FASTER` |
| `-10% <= Δ < -5%` | `FASTER` |
| `-5% <= Δ <= +5%` | `EQUIVALENT` |
| `+5% < Δ <= +10%` | `SLOWER` |
| `Δ > +10%` | `MUCH_SLOWER` |

## 6. Stability, Confirmation & Profiling

- Repeat overhead range `range_pp = max(repeat_overheads) - min(repeat_overheads)`:
  - `<= 3 pp`: `stable`
  - `> 3 .. 5 pp`: `moderate`
  - `> 5 pp`: `unstable`
- Confirmation (`5` repeats, reversed start order, symmetric warmup) runs once when `abs(overhead_pct) > 5.0` or `range_pp > 5.0` or repeat classifications disagree.
- Both `initial` and `confirmation` stats are preserved. If confirmation remains unstable or repeat classifications still disagree when `abs(overhead_pct) <= 10.0`, status is `INCONCLUSIVE`; if confirmation is stable (or consistently outside equivalence), status is `VALID` with confirmation's classification.
- When `abs(final_overhead_pct) > 10.0` after confirmation, bidirectional profiling (`Origin` vs `Raw` hooks) runs outside timing.

## 7. Status Separation

| Status | Meaning |
|---|---|
| `VALID` | Parity, runtime precision, and stability verified |
| `INVALID` | Parity mismatch or invalid comparison condition |
| `INCONCLUSIVE` | Unstable or inconsistent after confirmation |
| `SKIPPED` | Requested `device`/`dtype`/backend configuration unsupported |
| `ERROR` | Runtime or environment exception |

Classification applies **only** to `VALID` (and `INCONCLUSIVE` must not emit a conclusive classification; `INVALID`/`SKIPPED`/`ERROR` have `classification = null`).

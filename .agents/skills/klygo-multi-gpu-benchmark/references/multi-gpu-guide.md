# Refactor validation protocol

## Runtime and provenance

Verify GPU name/UUID/VRAM, driver and CUDA in the executing process. A visible
Colab page is not proof of a connected T4. Do not substitute local GPU results.
Set CUDA_VISIBLE_DEVICES before accelerator imports when isolating a physical
GPU; visible device 0 is logical cuda:0. Record actual device/dtype, not requests.
Inspect pyproject.toml, klygo/environments/profiles.toml and registry metadata;
reuse existing environment/prefix mechanisms. Select Keras Torch/TensorFlow
before import in separate fresh processes. Do not assume every dtype/backend
fits T4. Preserve OOM/timeouts; reduced workloads are separate configurations.

Use public models.benchmark() for LV1 and matching-checkpoint resume support.
Use resume=True only with compatible manifests. Preserve commit plus dirty
patch, command, interpreter, exact versions, stdout/stderr, traceback and source
hashes per attempt. Keep weights, datasets, environments and reports under the
artifact/cache layout. Use owning public APIs for orchestration; direct native
calls belong inside the independent Original reference boundary.

## Detector coverage

Recount concrete classes and map them to real registry IDs and versions. The
refactor baseline has 18 classes, excluding abstract Detector:

| Family | Concrete classes |
| --- | --- |
| Ultralytics | YOLODetect, YOLOWorldDetect |
| Hugging Face | DETRDetect, GroundingDinoDetect, Florence2Detect, LocateAnythingDetect |
| Torchvision / Torch | FasterRCNNDetect, TorchTinyYOLOV2Detect |
| Keras | KerasTinyYOLOV2Detect, DFineDetect, KerasHubRetinaNetDetect, KerasCVYOLOV8Detect |
| Other native backends | SuperGradientsYOLONASDetect, RFDETRDetect, Detectron2FasterRCNNDetect, MMDetRTMDetDetect, TensorFlowSSDMobileNetV2Detect, PaddlePPYOLOEDetect |

These are class names, not invented load IDs. Cover supported Keras engines,
presets and saved checkpoints explicitly. Keep missing classes in the coverage
denominator with reasons; extra YOLO aliases do not cover absent backends.

## LV1 refactor matrix

| Area | Required observations |
| --- | --- |
| Media | File/folder/ZIP/video/camera when available, PIL/ndarray/LazyImage/MediaFrames/list; stream/indexed exclusion, sampling/cache/reuse without decode, order/identity/FPS/capture cleanup; explicit tensor rejection |
| Pixels | External NumPy RGB/RGBA default, internal BGR metadata; uint8/float32/grayscale/alpha, no mutation or RGB/BGR guesses from shape; explicit float-to-PIL behavior, correct image/video save colors |
| Preprocessing | Recount transforms (target 66 in transforms.py); remove the specified 32 APIs and all stale exports/imports/examples/docs/tutorials; OpenCV/NumPy/SciPy executor, no Pillow pixel executor; rounding/padding/inverse geometry, soft masks/alpha/ranges/local RNG/lazy cache/empty-pipeline bypass |
| Hooks | Eight Input Hooks, zero Transform Hooks; PIL/NumPy/list/native-supported NHWC, mixed sizes, metadata/device/dtype, no hidden grouping or duplicate processor; HF mapping keeps integer masks/tokens |
| Managed / Native | Batch 1 and larger, partial batch, stream/materialized, workers/prefetch, lazy preprocessing and restored source identity/geometry |
| Hybrid / Raw | Whole source collection, no Klygo Media/preprocessing/batching/workers/prefetch/indexed; native processors stay where required, existing prefix routing, native batch/stream only if supported |
| Output | M/H standardized boxes/classes/scores; N/R native structure/count/order/dtype/values; prompt, threshold/IoU and source geometry |
| Keras | Direct Detector inheritance without _KerasImageDetector; converter config, mixed sizes in one call or explicit error, saved preprocessor reuse, decoder state restored after exceptions |
| Graphics | Independent RGB/BGR/alpha/Unicode rendering without source mutation; Detection.image PIL RGB, plot() PIL RGB, plot(format="rgb"/"bgr") arrays, show/save and collection save_images/save_video call sites |

Do not claim camera coverage without an actual capture source. Never hide
unsupported mixed-size batching by splitting it into inference groups. Check
removed aliases and _render call sites against the specification; target APIs
must not be assumed present before implementation.

Target hooks: TorchvisionInput, TorchImageInput, KerasImageInput,
HuggingFaceTensorInput, Detectron2Input, MMDetectionInput, TFDetectionInput,
PaddleDetectionInput. Native-predict backends need no symmetry-only hooks.
Verify proposed hook signatures in source before calling them.

## Ownership and independent reference

| Pipeline | Input ownership | Output ownership |
| --- | --- | --- |
| Original | Direct upstream API with native processor | Native |
| Raw (R) | Backend-oriented through Klygo routing | Native |
| Hybrid (H) | Backend-oriented through Klygo routing | Klygo |
| Native (N) | Klygo Media/preprocessing/batching | Native |
| Managed (M) | Klygo Media/preprocessing/batching | Klygo |

Streaming is a capability/variant, not another ownership mode. Original must
not call Klygo predict or Input Hooks. For tensor/record models independently
call the native processor from the same PIL/NumPy input, then matching
forward/generate/decode. Native-predict backends use their native API with the
same parameters. Never compare Raw preprocessing plus inference against a
tensor-only Original forward or preprocess already prepared inputs twice.

Check native structure/shape/dtype/count/order/values before timing, plus
boxes/classes/scores/geometry where applicable. Record backend/dtype-appropriate
tolerances and maximum drift; do not relax tolerances merely to hide mismatches.
Parity is separate from model accuracy and cannot establish COCO mAP quality.

## Raw Performance Gate

Raw must reach 99% of Original throughput for each required detector and
configuration. Cover single and multi-image inputs where supported, CPU/GPU and
appropriate precision; disclose measured axes. H/N/M are diagnostic measurements
without the Raw threshold. Do not average results across models for acceptance.

Pin commit/patch, versions, weights/checksum, processor config, seed, device,
dtype/device_map, thread policy, input digest/count/order/shapes/color and native
parameters. Exclude loading/network/setup from steady-state timing; report cold
start separately. Warm both sides (recommended at least 10 calls or until
stable), synchronize the accelerator before/after timed regions, exhaust
native generators, and disable progress/render/save/logging in timed regions.
Alternate Original/Raw calls (recommended at least 30 pairs). Keep every pair
ID and elapsed time; increase work or collect independent runs near the gate.
Profile processor/conversion/transfer/inference/output/call counts separately.

```text
FPS = total_images / total_elapsed_seconds
raw_efficiency_pct = 100 * FPS_raw / FPS_original
latency_overhead_pct = 100 * (latency_raw / latency_original - 1)
```

Use equal work counts and aggregate elapsed time, not ratios of median FPS.
Report median/p95 latency separately. Compute a 95% CI for the throughput ratio;
for paired bootstrap resample pair indices jointly and recompute from summed
images/times. Record method, seed/resamples and within-session limitations.
Legacy median intervals or cross-mode overhead are not this acceptance gate.

| Gate status | Condition |
| --- | --- |
| PASS | Equivalent output, compliant HR architecture, CI lower bound >= 99% |
| FAIL | Output mismatch, HR architecture violation, or CI upper bound < 99% |
| INCONCLUSIVE | CI crosses 99%; collect further evidence |
| UNSUPPORTED / SKIPPED_ENVIRONMENT | Native capability/environment prevents comparison; state reason, never PASS |
| TIMEOUT / runtime failure | Preserve error/partial samples; do not discard failures to improve ratios |

Do not claim complete acceptance with required FAIL/INCONCLUSIVE cases or
unmeasured cases. Document blockers for explicit review rather than counting
unsupported/skipped rows as successful inference.

## Repair and deliver evidence

For each mismatch retain expected/observed output, maximum box/score drift,
shape/count/color/identity differences, traceback and failing configuration.
Inspect metadata/prefix routing, prompts, native processor counts, color/layout,
copies/device transfer/synchronization and native passthrough. Fix wrapper
contracts/overhead without changing model algorithms, precision, image count,
native work or acceptance criteria to obtain a pass. Rerun failing cases,
related regressions, LV1 and relevant measurements after each change.

Save attempts separately with implementation hash/patch and predecessor ID.
Reuse unaffected results only with matching implementation, fixtures, hardware,
environment and protocol. Never combine pre-fix and post-fix timing samples in
one CI. Isolate dependency repairs, retain unknown failures, and stop automatic
retries when the same unexplained failure recurs.

Deliver raw JSON/CSV/logs and a readable report with at least:

```text
model_id, detector_class, backend, backend_version, commit, patch_digest,
weights, weights_checksum, device, actual_device, dtype, actual_dtype,
input_type, image_count, input_shapes, input_digest, native_parameters,
processor_configuration, seed, threads, warmup, repeats, original_fps,
raw_fps, raw_efficiency_pct, original_latency_ms, raw_latency_ms, p95_ms,
ci95_low, ci95_high, output_equivalent, status, reason, attempt_id
```

Include H/N/M rows with named boundaries, individual paired samples, coverage
counts, missing cases and a before/after fix table. Preserve partial reports on
failure. Keep failed rows visible without ranking zero placeholders as FPS.
Preserve full evidence before Colab expires. If a ZIP is requested, use
archive.compress outside the source report directory and exclude weights,
datasets and environments. Do not auto-push results or publish a release.

## Legacy component runner limits

scripts/run_benchmark.py forwards the existing release CLI unchanged. Inspect
help before dataset/scaling/Locate-repair/packaging options. Its dataset directory
feeds loaders/mining, not necessarily full-dataset inference. include-cpu-utils
currently applies only to the synthetic path; utility CUDA auto-detection may
differ from model device and requires CuPy separately. Lazy setup is not decode.

Locate-only repair and legacy completion.json validate that runner's protocol,
not all detector classes or the refactor gate. Preserve matching run_config.json
and runner hashes for supported resume paths. Historical evidence under
benchmarks/results/performance/ has its own recorded limits; never reuse its
measurements as current acceptance. A zero exit code, old six-path parity or a
Locate-only aggregation gate cannot substitute for full matrix review.

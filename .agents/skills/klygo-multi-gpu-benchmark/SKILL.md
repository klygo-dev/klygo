---
name: klygo-multi-gpu-benchmark
description: Validate the Klygo Media, Preprocessing and Inference refactor across current detector backends on T4 or other runtimes. Cover LV1 correctness, independent Original versus managed/native/hybrid/raw, the per-detector 99% Raw throughput gate, and discrepancy repair with preserved evidence.
---

# Klygo refactor validation and benchmarking

## Establish implementation and target separately

Read root `AGENTS.md` and the refactor specification supplied for the task.
Treat the specification as the target contract, not proof of implementation or
permission to publish, relicense, or execute unapproved remote code. Use current
source/signatures and CLI help for executable calls. Record implementation gaps
explicitly; never weaken the target to match an old runner or present proposed
hook signatures as implemented APIs.

Inspect these sources before choosing the matrix:

- `klygo/models/detection/__init__.py`, `models.json` and concrete detectors:
  current classes, concrete registry IDs, native capabilities and environments.
- `klygo/models/benchmark.py` and `klygo/models/_benchmark*.py`: public LV1,
  representative performance, independent references and checkpoint behavior.
- `klygo/models/detection/_inference.py`, `base.py`, hooks and call sites:
  four ownership modes, parameter routing and capability validation.
- `klygo/media/`, `klygo/preprocessing/`, `klygo/graphics/` and detection results:
  current exports and the refactored contracts.
- `benchmarks/gpu_suite/run.py`, `evaluate_release.py`, `raw_statistics.py` and
  current CLI help: legacy coverage and measurement gaps.

Read [the validation protocol](references/multi-gpu-guide.md) for the detailed
matrix, native comparison, statistical gate, reporting and repair rules.

## Choose the owning public API

Start LV1 with `models.benchmark()`. Its default compatibility preset selects
concrete registry candidates, all four modes and supported stream/packed cases.
Use concrete `backend/model-name` IDs when selecting a subset. Inspect the
manifest: registry candidates, detector classes and backend families are
separate coverage counts. Do not replace all-backend coverage with a fixed
historical nine-model allowlist.

```python
from klygo import models

report = models.benchmark(
    device="cuda:0",
    save="artifacts/benchmarks/t4_refactor_lv1",
    cache_dir="artifacts/benchmarks/input_cache",
)
```

This example requires a verified CUDA runtime and may provision environments
and download fixtures/weights. It is LV1 validation, not proof of native
parity or the 99% gate. Do not restate default preset, seed or mode arguments.
Start with one verified registry ID for smoke testing; retain every requested
detector for an all-backend run, including unavailable environments.

Use `models.benchmark(..., preset="representative")` only for its implemented
performance/accuracy coverage. Inspect its paths and references before claiming
Hybrid or independent Original coverage. If no public surface implements the
required paired Original/Raw experiment, extend the existing engine only at
that verified measurement gap, and validate it before running. Do not create a
parallel suite or wrap a single existing public call under a new name.

## Legacy runner boundary

`scripts/run_benchmark.py` stays a thin launcher for the existing release
orchestrator, useful for component measurements and historical reproduction:

```bash
python .agents/skills/klygo-multi-gpu-benchmark/scripts/run_benchmark.py --help
```

At the inspected baseline its engine has nine aliases and six raw/native/managed
stream variants, omits Hybrid, and calls Klygo `predict(mode="raw")` on the raw
path. That is not independent Original or full refactor acceptance. Reinspect
after runner changes. Do not invent all-detector, Hybrid or gate CLI flags, or
label a supported legacy command as full acceptance.

## Execution and acceptance

1. Record commit/dirty patch, environment versions, hardware identity, weights
   checksums, fixtures and native settings. Verify T4 in the executing runtime,
   not the local computer. Transfer the exact checkout/patch by an authorized
   route; testing does not require an automatic commit, push or release upload.
2. Recount classes and hooks. The supplied refactor targets 18 concrete detector
   classes, eight Input Hooks and zero Transform Hooks. Test supported Keras
   engines separately; aliases of one class do not cover other classes.
3. Run regression tests and LV1 before LV2. Cover media/color/identity,
   preprocessing/trace/RNG, hooks, four-mode inference, outputs and graphics,
   including removed exports and updated examples/docs/tutorials/call sites.
4. Compare independent Original with R/H/N/M on equivalent work. Raw/Hybrid
   receive the entire backend-oriented source; Managed/Native own media and
   batching. Keep native processors, output payloads and capability errors.
5. Apply the 99% Raw throughput gate per required detector/configuration using
   paired samples and a 95% interval. Never average away a failing model or
   substitute cross-mode parity for independent native equivalence.
6. Save raw samples, failures and before/after fixes under `artifacts/`. Resume
   only matching provenance; changed implementations get separate attempts.
   Deliver JSON/CSV, logs and a readable matrix with missing cases visible.

LV1 statuses: `PASS`, `UNSUPPORTED`, `EXPECTED_ERROR`, `FAIL`, `TIMEOUT`,
`SKIPPED_ENVIRONMENT`. The Raw gate additionally uses `INCONCLUSIVE`. Expected
rejection validates only that assertion; unsupported/skipped cases never count
as successful inference. Preserve original runner statuses alongside normalized
ones; do not imply the current runner already emits the target schema.

Do not claim full acceptance while required Raw cases fail or remain
inconclusive. Explicitly report unmeasured cases and environmental blockers.
License changes require their separate rights audit. Skill/CLI validation is
not a T4 benchmark result.

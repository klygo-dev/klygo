"""Deterministic candidate matrix generation for Runtime Compatibility Audit."""

from __future__ import annotations

from typing import Any, Dict, List


UNAVAILABLE_HARDWARE_AXES = [
    ("mps", "Apple MPS hardware unavailable on this host"),
    ("xpu", "Intel XPU hardware unavailable on this host"),
    ("tpu", "TPU hardware unavailable on this host"),
    ("multi-gpu", "Multi-GPU hardware unavailable on single-GPU/CPU host"),
]


def build_candidates_for_model(
    entry: Dict[str, Any],
    *,
    cuda_available: bool = False,
    keras_engines: List[str] | None = None,
    include_hardware_skips: bool = True,
) -> List[Dict[str, Any]]:
    """Build deterministic runtime, engine, device_map, and mode candidates for one model."""
    model_id = entry["model_id"]
    is_keras = bool(entry.get("is_keras", False))
    supports_dmap = bool(entry.get("supports_device_map", False))
    engines = keras_engines if (is_keras and keras_engines) else (["torch", "tensorflow", "jax"] if is_keras else [None])

    cases: List[Dict[str, Any]] = []

    def _add(
        case_id: str,
        *,
        axis: str,
        device: Any = None,
        dtype: Any = None,
        engine: str | None = None,
        device_map: Any = None,
        mode: str = "managed",
        execution: str = "single",
        pre_skip_reason: str | None = None,
    ) -> None:
        cases.append({
            "case_id": case_id,
            "model_id": model_id,
            "detector_class": entry["detector_class"],
            "environment_profile": entry["environment_profile"],
            "axis": axis,
            "requested_runtime": {
                "device": device,
                "dtype": dtype,
                "engine": engine,
                "device_map": device_map,
            },
            "mode": mode,
            "execution": execution,
            "prompt": entry.get("default_prompt"),
            "pre_skip_reason": pre_skip_reason,
        })

    # 1. Default runtime (explicitly device=None, dtype=None)
    primary_engine = engines[0] if is_keras else None
    _add("runtime:default", axis="runtime", device=None, dtype=None, engine=primary_engine)

    # 2. CPU runtimes
    _add("runtime:cpu+float32", axis="runtime", device="cpu", dtype="float32", engine=primary_engine)
    _add("runtime:cpu+bfloat16", axis="runtime", device="cpu", dtype="bfloat16", engine=primary_engine)

    # 3. CUDA runtimes (or SKIP when no CUDA GPU)
    cuda_skip = None if cuda_available else "CUDA GPU unavailable on this host"
    _add("runtime:cuda+float32", axis="runtime", device="cuda:0", dtype="float32", engine=primary_engine, pre_skip_reason=cuda_skip)
    _add("runtime:cuda+float16", axis="runtime", device="cuda:0", dtype="float16", engine=primary_engine, pre_skip_reason=cuda_skip)
    _add("runtime:cuda+bfloat16", axis="runtime", device="cuda:0", dtype="bfloat16", engine=primary_engine, pre_skip_reason=cuda_skip)

    # 4. Keras precision policy & alternate engines
    if is_keras:
        _add(
            "policy:cuda+mixed_float16",
            axis="policy",
            device="cuda:0",
            dtype="mixed_float16",
            engine=primary_engine,
            pre_skip_reason=cuda_skip,
        )
        for alt_engine in engines[1:]:
            _add(
                f"engine:{alt_engine}+default",
                axis="engine",
                device="cuda:0" if cuda_available else "cpu",
                dtype="float32",
                engine=alt_engine,
            )

    # 5. HuggingFace device_map
    if supports_dmap:
        _add(
            "device_map:auto",
            axis="device_map",
            device=None,
            dtype="float16" if cuda_available else "float32",
            device_map="auto",
            pre_skip_reason=cuda_skip,
        )

    # 6. Modes & Execution on primary verified device
    exec_device = "cuda:0" if cuda_available else "cpu"
    exec_dtype = "float16" if (entry["detector_class"] == "LocateAnythingDetect" and cuda_available) else "float32"
    for mode in ("managed", "native", "hybrid", "raw"):
        _add(f"mode:{mode}", axis="mode", device=exec_device, dtype=exec_dtype, engine=primary_engine, mode=mode, execution="single")
    _add("exec:batch2", axis="execution", device=exec_device, dtype=exec_dtype, engine=primary_engine, mode="managed", execution="batch2")
    _add("exec:stream", axis="execution", device=exec_device, dtype=exec_dtype, engine=primary_engine, mode="managed", execution="stream")
    _add("exec:packed", axis="execution", device=exec_device, dtype=exec_dtype, engine=primary_engine, mode="managed", execution="packed")

    # 7. Explicit SKIP entries for hardware unavailable on this host
    if include_hardware_skips:
        for hw_name, hw_reason in UNAVAILABLE_HARDWARE_AXES:
            _add(f"hw:{hw_name}", axis="hardware", device=hw_name, dtype="float32", engine=primary_engine, pre_skip_reason=hw_reason)

    return cases

"""11-state audit classification, runtime inspection, and coverage calculation."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple
import numpy as np


AUDIT_STATUSES = (
    "PASS",
    "FAIL",
    "MISSING",
    "MISMATCH",
    "UNSUPPORTED",
    "REVIEW",
    "SKIP",
    "ENV_ERROR",
    "OOM",
    "TIMEOUT",
    "UNKNOWN",
)


def _norm_dtype(val: Any) -> Optional[str]:
    if val is None:
        return None
    text = str(val).lower().replace("torch.", "").replace("tf.", "").replace("paddle.", "")
    if "mixed_float16" in text:
        return "mixed_float16"
    if "mixed_bfloat16" in text:
        return "mixed_bfloat16"
    if "bfloat16" in text:
        return "bfloat16"
    if "float16" in text or "half" in text:
        return "float16"
    if "float64" in text or "double" in text:
        return "float64"
    if "float32" in text or text == "float":
        return "float32"
    return text


def _norm_device(val: Any) -> Optional[str]:
    if val is None:
        return None
    text = str(val).lower().strip()
    text = text.replace("place(", "").rstrip(")")
    if text.startswith("gpu"):
        return text.replace("gpu", "cuda", 1)
    if text == "cuda":
        return "cuda:0"
    return text


def inspect_effective_runtime(
    detector: Any,
    *,
    requested_device: Optional[str],
    requested_dtype: Optional[str],
    engine: Optional[str] = None,
) -> Tuple[Dict[str, Any], bool, str]:
    """Inspect actual device, parameter/variable dtype, and policy of a loaded Klygo detector."""
    model = getattr(detector, "model", None)
    eff_device: Optional[str] = None
    eff_dtype: Optional[str] = None
    eff_policy: Optional[str] = None
    eff_dmap = getattr(model, "hf_device_map", None)

    # Keras policy check
    if engine is not None and model is not None:
        pol = getattr(model, "dtype_policy", None)
        if pol is not None:
            eff_policy = getattr(pol, "name", str(pol))
            eff_dtype = _norm_dtype(getattr(pol, "compute_dtype", eff_policy))

    # PyTorch / Paddle / Keras-Torch parameters
    if model is not None and hasattr(model, "parameters"):
        try:
            for p in model.parameters():
                if hasattr(p, "device") and str(p.device) == "meta":
                    continue
                if eff_device is None:
                    eff_device = _norm_device(getattr(p, "device", None) or getattr(p, "place", None))
                if eff_dtype is None:
                    eff_dtype = _norm_dtype(getattr(p, "dtype", None))
                break
        except Exception:
            pass

    # TensorFlow SavedModel signature
    sig = getattr(detector, "signature", None)
    if sig is not None and hasattr(sig, "structured_outputs"):
        dtypes = {_norm_dtype(getattr(v, "dtype", None)) for v in sig.structured_outputs.values()}
        eff_dtype = "float16" if "float16" in dtypes else "float32"

    # Ultralytics / SuperGradients / Paddle AMP flags
    meta_model = getattr(detector, "metadata", {}).get("model", {})
    meta_post = getattr(detector, "metadata", {}).get("post", {})
    cls_name = type(detector).__name__
    req_d = _norm_dtype(requested_dtype)
    req_dev = _norm_device(requested_device)

    if cls_name in ("YOLODetect", "YOLOWorldDetect") and req_d == "float16":
        if req_dev and req_dev.startswith("cuda"):
            eff_dtype = "float16"
    elif cls_name == "SuperGradientsYOLONASDetect" and meta_post.get("fp16"):
        eff_dtype = "float16"
    elif cls_name == "PaddlePPYOLOEDetect" and _norm_dtype(meta_model.get("dtype")) == "float16":
        eff_dtype = "float16"
        eff_policy = "paddle.amp.O1"
    elif cls_name == "MMDetRTMDetDetect" and getattr(detector, "_amp_dtype", None) is not None:
        eff_dtype = _norm_dtype(getattr(detector, "_amp_dtype", None))
        eff_policy = f"torch.amp.{eff_dtype}"

    effective = {
        "device": eff_device,
        "dtype": eff_dtype,
        "policy": eff_policy,
        "engine": engine,
        "device_map": dict(eff_dmap) if isinstance(eff_dmap, dict) else eff_dmap,
    }

    # Check device match if explicitly requested
    if req_dev is not None and eff_device is not None:
        req_base = req_dev.split(":")[0]
        eff_base = eff_device.split(":")[0]
        if req_base != eff_base:
            return effective, False, f"Requested device {requested_device} but effective device is {eff_device}"

    # Check dtype/policy match if explicitly requested
    if req_d is not None and eff_dtype is not None:
        if req_d in ("mixed_float16", "mixed_bfloat16"):
            if eff_policy and req_d not in eff_policy.lower():
                return effective, False, f"Requested policy {req_d} but effective policy is {eff_policy}"
        elif eff_dtype != req_d:
            return effective, False, f"Requested dtype {req_d} but effective dtype is {eff_dtype}"

    return effective, True, "Runtime verified"


def validate_output_sanity(output: Any, mode: str) -> Tuple[bool, str]:
    """Check that standardized outputs have finite boxes/scores and no NaN/Inf."""
    if mode == "native":
        if not isinstance(output, list) or len(output) != 1 or output[0] is None:
            return False, "Expected one Native result for the single-image probe"
        return True, "Native output present"
    try:
        frames = list(output) if hasattr(output, "__iter__") else [output]
        for idx, frame in enumerate(frames):
            boxes = getattr(frame, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                arr = np.asarray(boxes, dtype=np.float64)
                if not np.isfinite(arr).all():
                    return False, f"Frame {idx} has NaN/Inf boxes"
            scores = getattr(frame, "scores", None)
            if scores is not None and len(scores) > 0:
                sarr = np.asarray(scores, dtype=np.float64)
                if not np.isfinite(sarr).all():
                    return False, f"Frame {idx} has NaN/Inf scores"
        return True, f"Validated {len(frames)} detection frame(s)"
    except Exception as exc:
        return False, f"Output sanity check failed: {exc}"


def classify_error_kind(exc_text: str) -> str:
    """Distinguish OOM, ENV_ERROR, TIMEOUT, UNSUPPORTED, or generic runtime error."""
    low = (exc_text or "").lower()
    if "out of memory" in low or "cuda error: out of memory" in low or "alloc" in low and "memory" in low:
        return "OOM"
    if "timed out" in low or "timeout" in low:
        return "TIMEOUT"
    if any(tok in low for tok in ("modulenotfounderror", "importerror", "no module named", "libcudart", "could not find cuda")):
        return "ENV_ERROR"
    if any(tok in low for tok in ("does not support", "unsupported", "not implemented", "not supported", "cannot use this source")):
        return "UNSUPPORTED"
    return "ERROR"


def classify_case(
    *,
    origin_status: str,
    klygo_status: str,
    runtime_match: bool = True,
    output_valid: bool = True,
    klygo_error_kind: Optional[str] = None,
    pre_skip_reason: Optional[str] = None,
) -> str:
    """Map Origin + Klygo outcomes into the 11-state Runtime Audit taxonomy."""
    if pre_skip_reason is not None:
        return "SKIP"
    if klygo_error_kind in ("OOM", "TIMEOUT", "ENV_ERROR"):
        return klygo_error_kind
    if origin_status in ("OOM", "TIMEOUT", "ENV_ERROR"):
        return origin_status

    if origin_status == "SUPPORTED":
        if klygo_status == "OK":
            if not runtime_match:
                return "MISMATCH"
            if not output_valid:
                return "FAIL"
            return "PASS"
        if klygo_error_kind == "UNSUPPORTED":
            return "MISSING"
        return "FAIL"

    if origin_status == "UNSUPPORTED":
        if klygo_status == "OK":
            return "REVIEW"
        return "UNSUPPORTED"

    return "UNKNOWN"


def compute_coverage(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute verified native-supported coverage and per-status counts."""
    counts: Dict[str, int] = {s: 0 for s in AUDIT_STATUSES}
    for rec in records:
        st = rec.get("status", "UNKNOWN")
        counts[st] = counts.get(st, 0) + 1

    native_supported_verified = counts["PASS"] + counts["FAIL"] + counts["MISSING"] + counts["MISMATCH"]
    coverage_pct = (
        round(100.0 * counts["PASS"] / native_supported_verified, 2)
        if native_supported_verified > 0
        else None
    )
    return {
        "total_cases": sum(counts.values()),
        "native_supported_verified": native_supported_verified,
        "klygo_pass": counts["PASS"],
        "coverage_pct": coverage_pct,
        "counts": counts,
    }

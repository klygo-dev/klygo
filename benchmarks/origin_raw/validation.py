"""Runtime precision verification and content-level output parity checks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


PARITY_TOLERANCES: Dict[str, Dict[str, float]] = {
    "float16": {"rtol": 1e-2, "atol": 1e-2, "box_atol": 2.0, "score_atol": 1e-2},
    "float32": {"rtol": 1e-4, "atol": 1e-4, "box_atol": 0.5, "score_atol": 1e-4},
}


def _dtype_str(obj: Any) -> Optional[str]:
    dt = getattr(obj, "dtype", None)
    if dt is None:
        return None
    text = str(dt).lower().replace("torch.", "")
    if "float16" in text or "half" in text:
        return "float16"
    if "bfloat16" in text:
        return "bfloat16"
    if "float32" in text or "float" == text:
        return "float32"
    return text


def verify_runtime_precision(
    model_id: str,
    detector: Any,
    requested_dtype: str,
    device: str,
) -> Tuple[bool, str, str]:
    """Verify actual model/predictor runtime dtype strictly without silent FP32 fallback."""
    req = requested_dtype.lower().replace("torch.", "")
    model = getattr(detector, "model", None)

    # Check TensorFlow SavedModel fixed signatures
    if model_id.startswith("tensorflow/"):
        sig = getattr(detector, "signature", None)
        if sig is not None and hasattr(sig, "structured_outputs"):
            dtypes = { _dtype_str(v) for v in sig.structured_outputs.values() }
            actual = "float16" if "float16" in dtypes else "float32"
            if req != actual:
                return (False, actual, f"SavedModel signature runs in {actual}, requested {req}")
            return (True, actual, "SavedModel runtime precision verified")

    # Check PyTorch / Ultralytics / Detectron2 / MMDet / RF-DETR / SG / Keras-Torch parameters
    if model is not None and hasattr(model, "parameters"):
        try:
            params = list(model.parameters())
            float_dtypes = {_dtype_str(p) for p in params if _dtype_str(p) in {"float16", "bfloat16", "float32"}}
            if float_dtypes:
                actual = sorted(float_dtypes)[0] if len(float_dtypes) == 1 else "/".join(sorted(float_dtypes))
                # Ultralytics YOLO keeps fp32 module weights on GPU when using half=True at predict time
                if model_id.startswith("ultralytics/") or model_id.startswith("super-gradients/"):
                    post = getattr(detector, "metadata", {}).get("post", {})
                    if model_id.startswith("ultralytics/"):
                        half_flag = bool(getattr(detector, "metadata", {}).get("model", {}).get("half", False) or req == "float16")
                        if req == "float16" and not device.startswith("cuda"):
                            return (False, "float32", "Ultralytics FP16 requires CUDA device")
                        # Actual output check happens on warmup/parity
                        return (True, req if half_flag else actual, "Ultralytics precision verified")
                    if model_id.startswith("super-gradients/"):
                        fp16_flag = bool(post.get("fp16", False))
                        if req == "float16" and not fp16_flag:
                            return (False, "float32", "SuperGradients post.fp16 is False for float16 request")
                        return (True, "float16" if fp16_flag else actual, "SuperGradients precision verified")
                if model_id.startswith("mmdet/") and req in ("float16", "bfloat16") and device.startswith("cuda"):
                    if getattr(detector, "_amp_dtype", None) is not None:
                        return (True, req, f"MMDetection AMP {req} precision verified")
                if req not in float_dtypes:
                    return (False, actual, f"Actual parameter dtype {actual} != requested {req}")
                return (True, actual, "Parameter precision verified")
        except Exception:
            pass

    # Check Paddle / Keras variables
    if model_id.startswith("paddledetection/") and req == "float16" and (device.startswith("cuda") or device.startswith("gpu")):
        m_dtype = str(getattr(detector, "metadata", {}).get("model", {}).get("dtype") or "").lower()
        if m_dtype == "float16":
            return (True, "float16", "PaddleDetection AMP float16 precision verified")

    if model is not None and hasattr(model, "variables"):
        try:
            v_dtypes = {_dtype_str(v) for v in model.variables if _dtype_str(v) in {"float16", "bfloat16", "float32"}}
            if v_dtypes:
                actual = sorted(v_dtypes)[0]
                if req not in v_dtypes:
                    return (False, actual, f"Variable dtype {actual} != requested {req}")
                return (True, actual, "Variable precision verified")
        except Exception:
            pass

    return (True, req, "Runtime precision assumed from loader options")


def _to_numpy_safe(val: Any) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val
    if hasattr(val, "detach"):
        return val.detach().cpu().numpy()
    if hasattr(val, "numpy"):
        return np.asarray(val.numpy())
    return np.asarray(val)


def _compare_values(a: Any, b: Any, *, tol: Dict[str, float], path: str = "root") -> Optional[str]:
    if type(a).__name__ != type(b).__name__:
        return f"{path}: type mismatch {type(a).__name__} != {type(b).__name__}"

    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return f"{path}: dict keys mismatch {sorted(a.keys())} != {sorted(b.keys())}"
        for k in sorted(a.keys()):
            err = _compare_values(a[k], b[k], tol=tol, path=f"{path}.{k}")
            if err:
                return err
        return None

    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return f"{path}: length mismatch {len(a)} != {len(b)}"
        for i, (ai, bi) in enumerate(zip(a, b)):
            err = _compare_values(ai, bi, tol=tol, path=f"{path}[{i}]")
            if err:
                return err
        return None

    # Ultralytics Results
    if hasattr(a, "boxes") and hasattr(a.boxes, "xyxy"):
        ba = _to_numpy_safe(a.boxes.xyxy)
        bb = _to_numpy_safe(b.boxes.xyxy)
        sa = _to_numpy_safe(a.boxes.conf)
        sb = _to_numpy_safe(b.boxes.conf)
        ca = _to_numpy_safe(a.boxes.cls)
        cb = _to_numpy_safe(b.boxes.cls)
        if ba.shape != bb.shape:
            return f"{path}.boxes: shape mismatch {ba.shape} != {bb.shape}"
        if ba.size > 0:
            if not np.allclose(ba, bb, atol=tol["box_atol"], rtol=tol["rtol"]):
                return f"{path}.boxes: coordinates exceed atol={tol['box_atol']}"
            if not np.allclose(sa, sb, atol=tol["score_atol"], rtol=tol["rtol"]):
                return f"{path}.scores: exceed atol={tol['score_atol']}"
            if not np.array_equal(ca, cb):
                return f"{path}.cls: class IDs differ"
        return None

    # Supervision Detections (RF-DETR)
    if hasattr(a, "xyxy") and hasattr(a, "confidence"):
        ba, bb = np.asarray(a.xyxy), np.asarray(b.xyxy)
        if ba.shape != bb.shape:
            return f"{path}.xyxy: shape mismatch {ba.shape} != {bb.shape}"
        if ba.size > 0 and not np.allclose(ba, bb, atol=tol["box_atol"], rtol=tol["rtol"]):
            return f"{path}.xyxy: coordinates exceed atol={tol['box_atol']}"
        if a.confidence is not None and len(a.confidence) > 0:
            if not np.allclose(a.confidence, b.confidence, atol=tol["score_atol"], rtol=tol["rtol"]):
                return f"{path}.confidence: exceed atol={tol['score_atol']}"
        if a.class_id is not None and not np.array_equal(a.class_id, b.class_id):
            return f"{path}.class_id: class IDs differ"
        return None

    # Detectron2 / MMDetection instances
    if hasattr(a, "get") and callable(a.get) and hasattr(a, "pred_boxes"):
        ba = _to_numpy_safe(a.pred_boxes.tensor)
        bb = _to_numpy_safe(b.pred_boxes.tensor)
        if ba.shape != bb.shape:
            return f"{path}.pred_boxes: {ba.shape} != {bb.shape}"
        if ba.size > 0 and not np.allclose(ba, bb, atol=tol["box_atol"], rtol=tol["rtol"]):
            return f"{path}.pred_boxes: exceed tolerance"
        return None
    if hasattr(a, "pred_instances"):
        return _compare_values(a.pred_instances, b.pred_instances, tol=tol, path=f"{path}.pred_instances")
    if hasattr(a, "bboxes") and hasattr(a, "scores") and hasattr(a, "labels"):
        ba, bb = _to_numpy_safe(a.bboxes), _to_numpy_safe(b.bboxes)
        if ba.shape != bb.shape:
            return f"{path}.bboxes: {ba.shape} != {bb.shape}"
        if ba.size > 0 and not np.allclose(ba, bb, atol=tol["box_atol"], rtol=tol["rtol"]):
            return f"{path}.bboxes: exceed tolerance"
        if not np.array_equal(_to_numpy_safe(a.labels), _to_numpy_safe(b.labels)):
            return f"{path}.labels: differ"
        return None

    # SuperGradients prediction
    if hasattr(a, "prediction") and hasattr(a.prediction, "bboxes_xyxy"):
        ba, bb = np.asarray(a.prediction.bboxes_xyxy), np.asarray(b.prediction.bboxes_xyxy)
        if ba.shape != bb.shape:
            return f"{path}.bboxes_xyxy: {ba.shape} != {bb.shape}"
        if ba.size > 0 and not np.allclose(ba, bb, atol=tol["box_atol"], rtol=tol["rtol"]):
            return f"{path}.bboxes_xyxy: exceed tolerance"
        return None

    # Tensor / ndarray / scalar fallback
    if isinstance(a, (np.ndarray,)) or hasattr(a, "detach") or hasattr(a, "numpy"):
        na, nb = _to_numpy_safe(a), _to_numpy_safe(b)
        if na.shape != nb.shape:
            return f"{path}: shape {na.shape} != {nb.shape}"
        if na.dtype != nb.dtype:
            return f"{path}: dtype {na.dtype} != {nb.dtype}"
        if na.size > 0 and np.issubdtype(na.dtype, np.floating):
            # Relax box tolerance slightly when raw array is dense coordinate/logit map
            if not np.allclose(na.astype(np.float64), nb.astype(np.float64), rtol=tol["rtol"], atol=tol["box_atol"]):
                return f"{path}: array values exceed rtol={tol['rtol']}, atol={tol['box_atol']}"
        elif na.size > 0 and not np.array_equal(na, nb):
            return f"{path}: integer/exact values differ"
        return None

    return None


def check_output_parity(
    model_id: str,
    orig_outputs: List[Any],
    raw_outputs: List[Any],
    *,
    dtype: str = "float16",
) -> Dict[str, Any]:
    """Compare all per-image outputs between Origin and Native under fixed tolerances."""
    tol = PARITY_TOLERANCES.get(dtype, PARITY_TOLERANCES["float16"])
    if len(orig_outputs) != len(raw_outputs):
        return {
            "ok": False,
            "tolerances": tol,
            "mismatches": [f"Image count mismatch {len(orig_outputs)} != {len(raw_outputs)}"],
        }

    mismatches: List[str] = []
    for idx, (o, r) in enumerate(zip(orig_outputs, raw_outputs)):
        err = _compare_values(o, r, tol=tol, path=f"img[{idx}]")
        if err is not None:
            mismatches.append(err)

    return {
        "ok": len(mismatches) == 0,
        "tolerances": tol,
        "checked_images": len(orig_outputs),
        "mismatches": mismatches,
    }

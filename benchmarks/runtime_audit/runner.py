"""Disconnect-safe CLI runner for Klygo Runtime Compatibility Audit."""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .candidates import build_candidates_for_model
from .classifier import (
    classify_case,
    classify_error_kind,
    inspect_effective_runtime,
    validate_output_sanity,
)
from .inventory import (
    AUDIT_WAVES,
    REPRESENTATIVE_18_MODELS,
    discover_registry_inventory,
)
from .reporting import log_audit, write_audit_reports, write_inventory_reports


def _safe_id(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def _make_sample_images() -> List[Image.Image]:
    rng = np.random.default_rng(42)
    imgs: List[Image.Image] = []
    for offset in (0, 60):
        arr = rng.integers(30, 220, size=(320, 320, 3), dtype=np.uint8)
        arr[40 + offset : 160 + offset, 50:190] = [210, 40, 40]
        imgs.append(Image.fromarray(arr, mode="RGB"))
    return imgs


def _cleanup_accelerator() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _detect_cuda() -> bool:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.returncode == 0 and bool(proc.stdout.strip())
    except Exception:
        return False


def _probe_origin_support(entry: Dict[str, Any], case: Dict[str, Any], klygo_exc: Optional[Exception]) -> str:
    """Determine whether native backend supports the requested runtime when Klygo failed."""
    req = case["requested_runtime"]
    cls = entry["detector_class"]
    err_text = str(klygo_exc or "").lower()

    # Known genuine native limitations with explicit backend evidence
    if cls == "TensorFlowSSDMobileNetV2Detect" and req.get("dtype") not in (None, "float32"):
        return "UNSUPPORTED"
    if cls == "MMDetRTMDetDetect" and req.get("dtype") in ("float16", "bfloat16"):
        return "UNSUPPORTED"
    if cls == "LocateAnythingDetect" and req.get("device") == "cpu":
        return "UNSUPPORTED"
    if cls in ("YOLODetect", "YOLOWorldDetect") and req.get("device") == "cpu" and req.get("dtype") == "float16":
        return "UNSUPPORTED"
    if cls == "SuperGradientsYOLONASDetect" and req.get("dtype") == "bfloat16":
        return "UNSUPPORTED"
    if "not implemented for 'half'" in err_text or "not implemented for 'bfloat16'" in err_text:
        return "UNSUPPORTED"
    if any(
        tok in err_text
        for tok in (
            "unable to find an engine",
            "cudnn_status_not_supported_arch_mismatch",
            "is not registered",
            "requires a batch of 1",
            "nms_kernel_impl",
        )
    ):
        return "UNSUPPORTED"
    if "bfloat16" in err_text and ("not support" in err_text or "unsupported" in err_text or "compute capability" in err_text):
        return "UNSUPPORTED"
    if "half" in err_text and "cpu" in err_text:
        return "UNSUPPORTED"
    if "does not support" in err_text and ("savedmodel" in err_text or "backend" in err_text):
        return "UNSUPPORTED"
    if classify_error_kind(err_text) in ("OOM", "TIMEOUT", "ENV_ERROR"):
        return classify_error_kind(err_text)
    return "SUPPORTED"


def execute_single_case(
    entry: Dict[str, Any],
    case: Dict[str, Any],
    *,
    detector_cache: Optional[Dict[Any, Any]] = None,
) -> Dict[str, Any]:
    """Run one audit case inside the current Python interpreter and return structured record."""
    now = _dt.datetime.now(_dt.timezone.utc).isoformat()
    req = case["requested_runtime"]
    record: Dict[str, Any] = {
        "model_id": entry["model_id"],
        "detector": entry["detector_class"],
        "backend": entry["backend"],
        "environment_profile": entry["environment_profile"],
        "case_id": case["case_id"],
        "axis": case["axis"],
        "requested_runtime": req,
        "effective_runtime": None,
        "mode": case["mode"],
        "execution": case["execution"],
        "prompt": case["prompt"],
        "python": platform.python_version(),
        "origin_status": "SKIP",
        "klygo_status": "SKIP",
        "status": "SKIP",
        "evidence": "",
        "error": None,
        "tested_at": now,
    }

    if case.get("pre_skip_reason"):
        record["evidence"] = case["pre_skip_reason"]
        return record

    from klygo import models

    images = _make_sample_images()
    load_kwargs: Dict[str, Any] = {}
    if req.get("device") is not None:
        dev = req["device"]
        if entry["detector_class"] == "TensorFlowSSDMobileNetV2Detect" and str(dev).startswith("cuda"):
            dev = str(dev).replace("cuda", "gpu", 1)
        load_kwargs["device"] = dev
    if req.get("dtype") is not None:
        load_kwargs["dtype"] = req["dtype"]
    if req.get("device_map") is not None:
        load_kwargs["device_map"] = req["device_map"]
    if entry.get("random_init_fallback"):
        load_kwargs["model_pretrained_weights"] = None
    if entry.get("requires_remote_code"):
        load_kwargs["model_trust_remote_code"] = True

    cache_key = (
        entry["model_id"],
        req.get("device"),
        req.get("dtype"),
        req.get("engine"),
        str(req.get("device_map")),
    )
    detector = None
    reused = False
    try:
        if detector_cache is not None and cache_key in detector_cache:
            detector = detector_cache[cache_key]
            reused = True
        else:
            if detector_cache is not None and detector_cache:
                detector_cache.clear()
                _cleanup_accelerator()
            detector = models.load(entry["model_id"], **load_kwargs)
            if detector_cache is not None:
                detector_cache[cache_key] = detector
        eff_runtime, rt_ok, rt_msg = inspect_effective_runtime(
            detector,
            requested_device=req.get("device"),
            requested_dtype=req.get("dtype"),
            engine=req.get("engine"),
        )
        record["effective_runtime"] = eff_runtime

        mode = case["mode"]
        execution = case["execution"]
        prompt = case.get("prompt")
        predict_kwargs: Dict[str, Any] = {"mode": mode, "verbose": False}
        if prompt is not None:
            predict_kwargs["prompt"] = prompt

        if execution == "single":
            src: Any = [images[0]] if mode in ("raw", "hybrid") else images[0]
            out = detector.predict(src, **predict_kwargs)
        elif execution == "batch2":
            out = detector.predict(images, batch=2, **predict_kwargs)
        elif execution == "stream":
            stream_out = detector.predict(images, stream=True, **predict_kwargs)
            first = next(iter(stream_out))
            if hasattr(stream_out, "close"):
                stream_out.close()
            out = [first]
        elif execution == "packed":
            out = detector.predict(images, packed=True, **predict_kwargs)
        else:
            out = detector.predict(images[0], **predict_kwargs)

        out_ok, out_msg = validate_output_sanity(out, mode)
        record["origin_status"] = "SUPPORTED"
        record["klygo_status"] = "OK" if out_ok else "FAIL"
        record["evidence"] = f"{rt_msg}; {out_msg}"
        record["status"] = classify_case(
            origin_status="SUPPORTED",
            klygo_status=record["klygo_status"],
            runtime_match=rt_ok,
            output_valid=out_ok,
        )
        if not rt_ok:
            record["error"] = rt_msg
        elif not out_ok:
            record["error"] = out_msg
    except Exception as exc:
        err_str = f"{type(exc).__name__}: {exc}"
        err_kind = classify_error_kind(err_str)
        origin_st = _probe_origin_support(entry, case, exc)
        record["origin_status"] = origin_st
        record["klygo_status"] = err_kind
        record["error"] = err_str[:600]
        record["evidence"] = err_str[:300]
        record["status"] = classify_case(
            origin_status=origin_st,
            klygo_status=err_kind,
            klygo_error_kind=err_kind,
        )
    finally:
        if not reused and detector_cache is None:
            del detector
            _cleanup_accelerator()

    return record


def _provision_gpu_wheel_if_needed(env, profile: str, run_env: Dict[str, str], cuda_available: bool) -> Optional[str]:
    if not cuda_available:
        return None
    if profile == "tensorflow":
        probe = subprocess.run(
            [str(env.python), "-c", "import tensorflow as tf; raise SystemExit(0 if tf.config.list_physical_devices('GPU') else 1)"],
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            env.install("tensorflow[and-cuda]")
    elif profile == "paddle":
        probe = subprocess.run(
            [str(env.python), "-c", "import paddle; raise SystemExit(0 if paddle.device.is_compiled_with_cuda() else 1)"],
            env=run_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode != 0:
            uv_bin = shutil.which("uv")
            cmd = (
                [uv_bin, "pip", "install", "--python", str(env.python), "paddlepaddle-gpu==3.3.0", "--index-url", "https://www.paddlepaddle.org.cn/packages/stable/cu126/"]
                if uv_bin
                else [str(env.python), "-m", "pip", "install", "paddlepaddle-gpu==3.3.0", "--index-url", "https://www.paddlepaddle.org.cn/packages/stable/cu126/"]
            )
            setup = subprocess.run(cmd, env=run_env, capture_output=True, text=True, timeout=600, check=False)
            if setup.returncode != 0:
                return (setup.stderr or setup.stdout)[-500:]
    return None


def _run_model_in_klygo_env(
    entry: Dict[str, Any],
    cases: List[Dict[str, Any]],
    args: argparse.Namespace,
    *,
    cuda_available: bool,
) -> List[Dict[str, Any]]:
    from klygo import environments

    profile = entry["environment_profile"]
    model_id = entry["model_id"]
    try:
        env = environments.install(profile, mode="venv", policy="reuse")
    except Exception as exc:
        now = _dt.datetime.now(_dt.timezone.utc).isoformat()
        return [
            {
                "model_id": model_id,
                "detector": entry["detector_class"],
                "backend": entry["backend"],
                "environment_profile": profile,
                "case_id": c["case_id"],
                "axis": c["axis"],
                "requested_runtime": c["requested_runtime"],
                "effective_runtime": None,
                "mode": c["mode"],
                "execution": c["execution"],
                "prompt": c["prompt"],
                "origin_status": "ENV_ERROR",
                "klygo_status": "ENV_ERROR",
                "status": "SKIP" if c.get("pre_skip_reason") else "ENV_ERROR",
                "evidence": c.get("pre_skip_reason") or str(exc),
                "error": None if c.get("pre_skip_reason") else str(exc),
                "tested_at": now,
            }
            for c in cases
        ]

    # Group cases by Keras engine (and isolate large 3B models by runtime so an FP32 OOM cannot kill FP16 cases)
    by_group: Dict[Any, List[Dict[str, Any]]] = {}
    isolate_by_runtime = entry["detector_class"] == "LocateAnythingDetect"
    for c in cases:
        req = c["requested_runtime"]
        gkey = (
            (req.get("engine"), req.get("device"), req.get("dtype"), str(req.get("device_map")))
            if isolate_by_runtime
            else req.get("engine")
        )
        by_group.setdefault(gkey, []).append(c)

    results: List[Dict[str, Any]] = []
    for gkey, eng_cases in by_group.items():
        engine = gkey[0] if isolate_by_runtime else gkey
        run_env = dict(env.environ)
        if engine is not None:
            run_env["KERAS_BACKEND"] = engine
        run_env.setdefault("MPLBACKEND", "Agg")

        prov_err = _provision_gpu_wheel_if_needed(env, profile, run_env, cuda_available)
        if prov_err:
            now = _dt.datetime.now(_dt.timezone.utc).isoformat()
            for c in eng_cases:
                results.append({
                    "model_id": model_id,
                    "detector": entry["detector_class"],
                    "backend": entry["backend"],
                    "environment_profile": profile,
                    "case_id": c["case_id"],
                    "axis": c["axis"],
                    "requested_runtime": c["requested_runtime"],
                    "effective_runtime": None,
                    "mode": c["mode"],
                    "execution": c["execution"],
                    "prompt": c["prompt"],
                    "origin_status": "ENV_ERROR",
                    "klygo_status": "ENV_ERROR",
                    "status": "ENV_ERROR",
                    "evidence": prov_err,
                    "error": prov_err,
                    "tested_at": now,
                })
            continue

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf_in, tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf_out:
            cases_in = Path(tf_in.name)
            cases_out = Path(tf_out.name)

        cases_in.write_text(json.dumps({"entry": entry, "cases": eng_cases}), encoding="utf-8")
        cmd = [
            str(env.python),
            "-m",
            "benchmarks.runtime_audit.runner",
            "--worker-cases-in",
            str(cases_in),
            "--worker-cases-out",
            str(cases_out),
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=run_env,
                timeout=max(args.timeout_s * max(len(eng_cases), 1), args.timeout_s),
                check=False,
            )
            if proc.returncode == 0 and cases_out.is_file() and cases_out.stat().st_size > 0:
                results.extend(json.loads(cases_out.read_text(encoding="utf-8")))
            else:
                now = _dt.datetime.now(_dt.timezone.utc).isoformat()
                oom_killed = proc.returncode in (-9, 137)
                for c in eng_cases:
                    if c.get("pre_skip_reason"):
                        st, orig_st, k_st, msg = "SKIP", "SKIP", "SKIP", c["pre_skip_reason"]
                    elif oom_killed:
                        st, orig_st, k_st, msg = "OOM", "OOM", "OOM", f"Worker killed by OS OOM-killer (exit code {proc.returncode})"
                    elif engine in ("tensorflow", "jax"):
                        st, orig_st, k_st, msg = "ENV_ERROR", "UNKNOWN", "ERROR", f"Worker exited with code {proc.returncode}"
                    else:
                        st, orig_st, k_st, msg = "FAIL", "UNKNOWN", "ERROR", f"Worker exited with code {proc.returncode}"
                    results.append({
                        "model_id": model_id,
                        "detector": entry["detector_class"],
                        "backend": entry["backend"],
                        "environment_profile": profile,
                        "case_id": c["case_id"],
                        "axis": c["axis"],
                        "requested_runtime": c["requested_runtime"],
                        "effective_runtime": None,
                        "mode": c["mode"],
                        "execution": c["execution"],
                        "prompt": c["prompt"],
                        "origin_status": orig_st,
                        "klygo_status": k_st,
                        "status": st,
                        "evidence": msg,
                        "error": None if st == "SKIP" else msg,
                        "tested_at": now,
                    })
        except subprocess.TimeoutExpired:
            now = _dt.datetime.now(_dt.timezone.utc).isoformat()
            for c in eng_cases:
                results.append({
                    "model_id": model_id,
                    "detector": entry["detector_class"],
                    "backend": entry["backend"],
                    "environment_profile": profile,
                    "case_id": c["case_id"],
                    "axis": c["axis"],
                    "requested_runtime": c["requested_runtime"],
                    "effective_runtime": None,
                    "mode": c["mode"],
                    "execution": c["execution"],
                    "prompt": c["prompt"],
                    "origin_status": "TIMEOUT",
                    "klygo_status": "TIMEOUT",
                    "status": "TIMEOUT",
                    "evidence": f"Worker timed out after {args.timeout_s}s/case",
                    "error": "TimeoutExpired",
                    "tested_at": now,
                })
        finally:
            cases_in.unlink(missing_ok=True)
            cases_out.unlink(missing_ok=True)

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Klygo Runtime Compatibility Audit Runner")
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--tier", choices=["representative", "all"], default="representative")
    parser.add_argument("--wave", type=int, choices=[1, 2, 3, 4, 5], default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--keras-engines", nargs="+", default=["torch", "tensorflow"])
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/runtime_audit"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-klygo-envs", action="store_true")
    parser.add_argument("--timeout-s", type=int, default=180)
    parser.add_argument("--worker-cases-in", type=Path, default=None)
    parser.add_argument("--worker-cases-out", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)

    # Worker subprocess mode
    if args.worker_cases_in is not None and args.worker_cases_out is not None:
        payload = json.loads(args.worker_cases_in.read_text(encoding="utf-8"))
        entry = payload["entry"]
        cases = payload["cases"]
        out_records: List[Dict[str, Any]] = []
        total = len(cases)
        cache: Dict[Any, Any] = {}
        try:
            for idx, case in enumerate(cases, start=1):
                rec = execute_single_case(entry, case, detector_cache=cache)
                log_audit(idx, total, rec["status"], rec["model_id"], rec["case_id"], rec.get("error") or rec.get("evidence") or "")
                out_records.append(rec)
        finally:
            cache.clear()
            _cleanup_accelerator()
        args.worker_cases_out.write_text(json.dumps(out_records, indent=2), encoding="utf-8")
        return

    inventory = discover_registry_inventory()
    write_inventory_reports(args.output_dir, inventory)
    if args.inventory_only:
        print(f"Inventory written: {len(inventory)} models -> {args.output_dir / 'inventory.md'}")
        return

    by_id = {item["model_id"]: item for item in inventory}
    if args.wave is not None:
        selected_ids = AUDIT_WAVES[args.wave]
    elif args.models is not None:
        selected_ids = args.models
    elif args.tier == "all":
        selected_ids = [item["model_id"] for item in inventory]
    else:
        selected_ids = REPRESENTATIVE_18_MODELS

    cuda_available = _detect_cuda()
    models_dir = args.output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for m_idx, mid in enumerate(selected_ids, start=1):
        if mid not in by_id:
            print(f"WARNING: model_id {mid!r} not found in registry; skipping.")
            continue
        entry = by_id[mid]
        model_file = models_dir / f"{_safe_id(mid)}.json"
        if args.resume and model_file.is_file():
            log_audit(m_idx, len(selected_ids), "SKIP", mid, "model:resumed", "Loaded existing model audit JSON")
            continue

        cases = build_candidates_for_model(
            entry,
            cuda_available=cuda_available,
            keras_engines=args.keras_engines,
        )
        if args.use_klygo_envs:
            records = _run_model_in_klygo_env(entry, cases, args, cuda_available=cuda_available)
        else:
            records = []
            for idx, case in enumerate(cases, start=1):
                rec = execute_single_case(entry, case)
                log_audit(idx, len(cases), rec["status"], rec["model_id"], rec["case_id"], rec.get("error") or rec.get("evidence") or "")
                records.append(rec)

        model_file.write_text(json.dumps(records, indent=2), encoding="utf-8")

        # Update aggregate reports immediately after every model for disconnect safety
        all_records: List[Dict[str, Any]] = []
        for p in sorted(models_dir.glob("*.json")):
            all_records.extend(json.loads(p.read_text(encoding="utf-8")))
        write_audit_reports(args.output_dir, all_records)


if __name__ == "__main__":
    main()

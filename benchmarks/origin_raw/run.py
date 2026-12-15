"""CLI and execution engine for Origin-Raw Standard v1."""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .dataset import DEFAULT_MANIFEST, build_coco15_manifest, load_coco15
from .origins import (
    ALL_13_MODELS,
    MODEL_PROFILE_MAP,
    WAVES,
    make_original_runner,
    profile_bidirectional,
    sync_device,
)
from .reporting import _safe_id, log_event, write_all_reports, write_detail_report
from .statistics import needs_confirmation, resolve_outcome, summarize_timings
from .validation import check_output_parity, verify_runtime_precision


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def _git_commit() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _gpu_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {"name": "none", "driver": "unknown"}
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 2:
                info = {"name": parts[0], "driver": parts[1]}
    except Exception:
        pass
    return info


def _run_repeats(
    orig_fn,
    detector,
    images,
    image_entries: List[Dict[str, Any]],
    *,
    repeats: int,
    start_with_origin: bool,
    device: str,
    checkpoint_path: Optional[Path] = None,
    checkpoint_meta: Optional[Dict[str, Any]] = None,
    phase: str = "initial",
) -> Tuple[List[List[int]], List[List[int]], List[Dict[str, Any]]]:
    """Run ``repeats`` alternating Origin/Raw phases at batch 1 and record per-image timings."""
    orig_ns_by_rep: List[List[int]] = []
    raw_ns_by_rep: List[List[int]] = []
    raw_records: List[Dict[str, Any]] = []

    completed_rep = 0
    if checkpoint_path is not None and checkpoint_path.is_file() and checkpoint_meta is not None:
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        saved_phase = saved.get("phases", {}).get(phase)
        if saved_phase:
            if saved.get("commit") != checkpoint_meta.get("commit") or saved.get("config") != checkpoint_meta.get("config"):
                raise RuntimeError(
                    f"Cannot resume {checkpoint_meta.get('model_id')}: commit or config differs from checkpoint."
                )
            orig_ns_by_rep = list(saved_phase["orig_ns_by_rep"])
            raw_ns_by_rep = list(saved_phase["raw_ns_by_rep"])
            raw_records = list(saved_phase["raw_records"])
            completed_rep = len(orig_ns_by_rep)

    for rep in range(completed_rep, repeats):
        origin_first = start_with_origin if (rep % 2 == 0) else (not start_with_origin)
        order_label = "Origin->Raw" if origin_first else "Raw->Origin"
        o_ns: List[int] = [0] * len(images)
        r_ns: List[int] = [0] * len(images)

        for idx, (img, entry) in enumerate(zip(images, image_entries)):
            if origin_first:
                sync_device(device)
                t0 = time.perf_counter_ns()
                orig_fn(img)
                sync_device(device)
                o_ns[idx] = time.perf_counter_ns() - t0

                sync_device(device)
                t0 = time.perf_counter_ns()
                detector.predict([img], mode="raw", verbose=False)
                sync_device(device)
                r_ns[idx] = time.perf_counter_ns() - t0
            else:
                sync_device(device)
                t0 = time.perf_counter_ns()
                detector.predict([img], mode="raw", verbose=False)
                sync_device(device)
                r_ns[idx] = time.perf_counter_ns() - t0

                sync_device(device)
                t0 = time.perf_counter_ns()
                orig_fn(img)
                sync_device(device)
                o_ns[idx] = time.perf_counter_ns() - t0

            raw_records.append({
                "phase": phase,
                "repeat": rep,
                "image_id": entry["image_id"],
                "filename": entry["filename"],
                "order": order_label,
                "origin_ns": o_ns[idx],
                "raw_ns": r_ns[idx],
            })

        orig_ns_by_rep.append(o_ns)
        raw_ns_by_rep.append(r_ns)

        if checkpoint_path is not None and checkpoint_meta is not None:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.is_file() else dict(checkpoint_meta)
            ckpt.setdefault("phases", {})[phase] = {
                "orig_ns_by_rep": orig_ns_by_rep,
                "raw_ns_by_rep": raw_ns_by_rep,
                "raw_records": raw_records,
            }
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint_path.write_text(json.dumps(ckpt), encoding="utf-8")

    return orig_ns_by_rep, raw_ns_by_rep, raw_records


def measure_single_model(
    model_id: str,
    model_index: int,
    image_entries: List[Dict[str, Any]],
    images: List[Any],
    manifest_hash: str,
    *,
    device: str = "cuda:0",
    dtype: str = "float16",
    warmup: int = 10,
    repeats: int = 3,
    confirmation_repeats: int = 5,
    seed: int = 42,
    output_dir: Optional[Path] = None,
    resume: bool = False,
) -> Dict[str, Any]:
    from klygo import models

    commit = _git_commit()
    cfg = {
        "device": device,
        "dtype": dtype,
        "warmup": warmup,
        "repeats": repeats,
        "confirmation_repeats": confirmation_repeats,
        "seed": seed,
        "manifest_sha256": manifest_hash,
    }
    base_record: Dict[str, Any] = {
        "model_id": model_id,
        "backend": MODEL_PROFILE_MAP.get(model_id, "unknown"),
        "commit": commit,
        "python": platform.python_version(),
        "os": platform.platform(),
        "gpu": _gpu_info(),
        "requested_device": device,
        "requested_dtype": dtype,
        "actual_dtype": None,
        "config": cfg,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }

    detail_path = (output_dir / "details" / f"{_safe_id(model_id)}.json") if output_dir else None
    if resume and detail_path is not None and detail_path.is_file():
        existing = json.loads(detail_path.read_text(encoding="utf-8"))
        if existing.get("status") in {"VALID", "INVALID", "INCONCLUSIVE", "SKIPPED"}:
            if existing.get("commit") != commit or existing.get("config") != cfg:
                raise RuntimeError(f"Cannot resume {model_id}: commit or config changed.")
            log_event("SKIP", model_id, f"Resumed completed record ({existing['status']})")
            return existing

    load_kwargs: Dict[str, Any] = {"device": device, "dtype": dtype}
    if model_id == "super-gradients/yolo-nas-s":
        load_kwargs["model_pretrained_weights"] = None
    if model_id == "tensorflow/ssd-mobilenet-v2-320-coco" and device.startswith("cuda"):
        load_kwargs["device"] = "gpu:0"

    try:
        log_event("LOAD", model_id, f"Loading with device={load_kwargs['device']} dtype={dtype}")
        detector = models.load(model_id, **load_kwargs)
    except Exception as exc:
        msg = str(exc)
        status = "SKIPPED" if ("dtype" in msg.lower() or "float16" in msg.lower() or "half" in msg.lower() or "not support" in msg.lower() or isinstance(exc, (TypeError, ValueError))) else "ERROR"
        base_record.update({"status": status, "classification": None, "reason": msg})
        return base_record

    prec_ok, actual_dtype, prec_reason = verify_runtime_precision(model_id, detector, dtype, device)
    base_record["actual_dtype"] = actual_dtype
    if not prec_ok:
        base_record.update({"status": "SKIPPED", "classification": None, "reason": prec_reason})
        log_event("SKIP", model_id, prec_reason)
        return base_record

    try:
        orig_fn = make_original_runner(model_id, device, dtype, detector)
    except Exception as exc:
        base_record.update({"status": "ERROR", "classification": None, "reason": f"Origin setup failed: {exc}"})
        return base_record

    # Outside timing: verify parity across all 15 images + immutability check
    log_event("PRTY", model_id, f"Checking content parity across {len(images)} images")
    state_before = dict(detector._predict_config)
    orig_outs = [orig_fn(im) for im in images]
    raw_outs = [detector.predict([im], mode="raw", verbose=False) for im in images]
    state_after = dict(detector._predict_config)
    parity = check_output_parity(model_id, orig_outs, raw_outs, dtype=dtype)
    if state_before != state_after:
        parity["ok"] = False
        parity.setdefault("mismatches", []).append("Detector _predict_config mutated during raw inference")
    base_record["parity"] = parity

    if not parity["ok"]:
        base_record.update({
            "status": "INVALID",
            "classification": None,
            "reason": f"Parity mismatch: {parity['mismatches'][:3]}",
        })
        log_event("FAIL", model_id, base_record["reason"])
        return base_record

    # Warmup outside timing
    log_event("WARM", model_id, f"{warmup} calls per side")
    for w_idx in range(warmup):
        im = images[w_idx % len(images)]
        sync_device(device)
        orig_fn(im)
        sync_device(device)
        detector.predict([im], mode="raw", verbose=False)
        sync_device(device)

    ckpt_path = (output_dir / "checkpoints" / f"{_safe_id(model_id)}.json") if (output_dir and resume) else None
    ckpt_meta = {"model_id": model_id, "commit": commit, "config": cfg}
    start_with_origin = (model_index % 2 == 0)

    log_event("MEAS", model_id, f"Initial {repeats} repeats x {len(images)} images (start_origin={start_with_origin})")
    o_ns, r_ns, raw_records = _run_repeats(
        orig_fn,
        detector,
        images,
        image_entries,
        repeats=repeats,
        start_with_origin=start_with_origin,
        device=device,
        checkpoint_path=ckpt_path,
        checkpoint_meta=ckpt_meta,
        phase="initial",
    )
    initial_stats = summarize_timings(o_ns, r_ns, seed=seed)
    base_record["initial"] = initial_stats

    confirmation_stats = None
    conf_records: List[Dict[str, Any]] = []
    if needs_confirmation(initial_stats) and confirmation_repeats > 0:
        log_event("CONF", model_id, f"Triggering {confirmation_repeats}-repeat confirmation (reversed order)")
        for w_idx in range(warmup):
            im = images[w_idx % len(images)]
            sync_device(device)
            detector.predict([im], mode="raw", verbose=False)
            sync_device(device)
            orig_fn(im)
            sync_device(device)

        c_o_ns, c_r_ns, conf_records = _run_repeats(
            orig_fn,
            detector,
            images,
            image_entries,
            repeats=confirmation_repeats,
            start_with_origin=(not start_with_origin),
            device=device,
            checkpoint_path=ckpt_path,
            checkpoint_meta=ckpt_meta,
            phase="confirmation",
        )
        confirmation_stats = summarize_timings(c_o_ns, c_r_ns, seed=seed)
    base_record["confirmation"] = confirmation_stats

    final_stats = confirmation_stats or initial_stats
    status, classification, reason = resolve_outcome(parity["ok"], initial_stats, confirmation_stats)
    base_record["status"] = status
    base_record["classification"] = classification
    base_record["reason"] = reason
    base_record["raw_timings"] = raw_records + conf_records

    if abs(float(final_stats["overhead_pct"])) > 10.0:
        log_event("PROF", model_id, "Running bidirectional profiling (|overhead| > 10%)")
        base_record["profiling"] = profile_bidirectional(detector, orig_fn, images[0], device)
    else:
        base_record["profiling"] = None

    log_event("DONE", model_id, f"{status} | {classification or '-'} | {final_stats['overhead_pct']:+.2f}%")
    return base_record


def _provision_gpu_wheel_if_needed(env, profile: str, run_env: Dict[str, str], device: str) -> Optional[str]:
    if not device.startswith("cuda"):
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
                return (setup.stderr or setup.stdout)[-800:]
    return None


def _run_in_klygo_env(model_id: str, model_index: int, args: argparse.Namespace) -> Dict[str, Any]:
    from klygo import environments

    profile = MODEL_PROFILE_MAP[model_id]
    try:
        env = environments.install(profile, mode="venv", policy="reuse")
    except Exception as exc:
        return {"model_id": model_id, "backend": profile, "status": "SKIPPED", "classification": None, "reason": str(exc)}

    run_env = dict(env.environ)
    if profile in {"keras", "keras-hub", "keras-cv"}:
        run_env["KERAS_BACKEND"] = "torch"
    run_env.setdefault("MPLBACKEND", "Agg")

    prov_err = _provision_gpu_wheel_if_needed(env, profile, run_env, args.device)
    if prov_err:
        return {"model_id": model_id, "backend": profile, "status": "ERROR", "classification": None, "reason": prov_err}

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)

    cmd = [
        str(env.python),
        "-m",
        "benchmarks.origin_raw.run",
        "--models",
        model_id,
        "--model-index-offset",
        str(model_index),
        "--manifest",
        str(args.manifest),
        "--cache-dir",
        str(args.cache_dir),
        "--device",
        args.device,
        "--dtype",
        args.dtype,
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--confirmation-repeats",
        str(args.confirmation_repeats),
        "--seed",
        str(args.seed),
        "--output-dir",
        str(args.output_dir),
        "--single-result-json",
        str(out_json),
    ]
    if args.resume:
        cmd.append("--resume")

    proc = subprocess.run(cmd, env=run_env, check=False)
    try:
        if proc.returncode != 0 or not out_json.is_file():
            return {"model_id": model_id, "backend": profile, "status": "ERROR", "classification": None, "reason": f"Worker exited with code {proc.returncode}"}
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        out_json.unlink(missing_ok=True)


def build_arg_parser() -> argparse.ArgumentParser:
    cfg = json.loads(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="Origin-Raw Standard v1 Benchmark Runner")
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument("--annotations-json", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-dir", type=Path, default=Path("artifacts/coco15/images"))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--wave", type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument("--model-index-offset", type=int, default=0)
    parser.add_argument("--device", default=cfg["device"])
    parser.add_argument("--dtype", default=cfg["dtype"])
    parser.add_argument("--warmup", type=int, default=cfg["warmup"])
    parser.add_argument("--repeats", type=int, default=cfg["repeats"])
    parser.add_argument("--confirmation-repeats", type=int, default=cfg["confirmation_repeats"])
    parser.add_argument("--seed", type=int, default=cfg["seed"])
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/origin_raw"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--use-klygo-envs", action="store_true")
    parser.add_argument("--single-result-json", type=Path, default=None)
    return parser


def main(argv: Optional[List[str]] = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.build_manifest:
        if args.annotations_json is None:
            raise ValueError("--annotations-json is required with --build-manifest")
        out = build_coco15_manifest(args.annotations_json, args.manifest, args.cache_dir, seed=args.seed)
        print(f"Manifest built: {out}")
        return

    if args.wave is not None:
        selected = WAVES[args.wave]
        offset = sum(len(WAVES[w]) for w in range(1, args.wave))
    elif args.models is not None:
        selected = args.models
        offset = args.model_index_offset
    else:
        selected = ALL_13_MODELS
        offset = 0

    if args.use_klygo_envs:
        for i, mid in enumerate(selected):
            rec = _run_in_klygo_env(mid, offset + i, args)
            write_detail_report(args.output_dir, rec)
    else:
        entries, pil_images, manifest_hash = load_coco15(args.manifest, args.cache_dir)
        for i, mid in enumerate(selected):
            rec = measure_single_model(
                mid,
                offset + i,
                entries,
                pil_images,
                manifest_hash,
                device=args.device,
                dtype=args.dtype,
                warmup=args.warmup,
                repeats=args.repeats,
                confirmation_repeats=args.confirmation_repeats,
                seed=args.seed,
                output_dir=args.output_dir,
                resume=args.resume,
            )
            write_detail_report(args.output_dir, rec)
            if args.single_result_json is not None and len(selected) == 1:
                args.single_result_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")

    if args.single_result_json is None:
        details_dir = args.output_dir / "details"
        all_records = [
            json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(details_dir.glob("*.json"))
        ] if details_dir.is_dir() else []
        write_all_reports(args.output_dir, all_records)


if __name__ == "__main__":
    main()

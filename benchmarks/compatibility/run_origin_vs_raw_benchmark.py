"""Standalone Origin-vs-Raw Optimization Benchmark (outside LV1/LV2/LV3).

Compares each backend's independent native ``Original`` inference pipeline against
Klygo ``mode="raw"`` under strictly equivalent inputs, weights, device, dtype, and
post-processing settings to locate wrapper/hook overhead for optimization.

Thresholds:
    - PASS:      parity_ok and raw_efficiency_pct >= 99.0%
    - WARN:      parity_ok and 95.0% <= raw_efficiency_pct < 99.0%
    - NEEDS_FIX: parity mismatch or raw_efficiency_pct < 95.0%
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


ALL_13_MODELS: List[str] = [
    "ultralytics/yolov8n",
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
    "huggingface/detr-resnet-50",
    "torch/tiny-yolov2-voc",
    "keras/tiny-yolov2-voc",
    "keras-hub/dfine-nano-coco",
    "keras-cv/yolo-v8-m-pascalvoc",
    "tensorflow/ssd-mobilenet-v2-320-coco",
    "rfdetr/nano",
    "detectron2/faster-rcnn-r50-fpn",
    "mmdet/rtmdet-tiny",
    "paddledetection/ppyoloe-plus-s-coco",
    "super-gradients/yolo-nas-s",
]

MODEL_PROFILE_MAP: Dict[str, str] = {
    "ultralytics/yolov8n": "ultralytics",
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn": "torchvision",
    "huggingface/detr-resnet-50": "transformers",
    "torch/tiny-yolov2-voc": "torch",
    "keras/tiny-yolov2-voc": "keras",
    "keras-hub/dfine-nano-coco": "keras-hub",
    "keras-cv/yolo-v8-m-pascalvoc": "keras-cv",
    "tensorflow/ssd-mobilenet-v2-320-coco": "tensorflow",
    "rfdetr/nano": "rfdetr",
    "detectron2/faster-rcnn-r50-fpn": "detectron2",
    "mmdet/rtmdet-tiny": "mmdet",
    "paddledetection/ppyoloe-plus-s-coco": "paddle",
    "super-gradients/yolo-nas-s": "super-gradients",
}


def _sync_device(device: str) -> None:
    if device.startswith("cuda") or device.startswith("gpu"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass
        try:
            import paddle

            if paddle.device.is_compiled_with_cuda():
                paddle.device.synchronize()
        except ImportError:
            pass


def _paired_bootstrap_ci(
    orig_times: Sequence[float],
    raw_times: Sequence[float],
    image_count: int,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(orig_times)
    orig_arr = np.asarray(orig_times, dtype=np.float64)
    raw_arr = np.asarray(raw_times, dtype=np.float64)
    ratios = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        fps_orig = (n * image_count) / float(orig_arr[idx].sum())
        fps_raw = (n * image_count) / float(raw_arr[idx].sum())
        ratios[i] = 100.0 * fps_raw / fps_orig
    low, high = np.percentile(ratios, [2.5, 97.5])
    return float(low), float(high)


def _load_real_images(image_dir: Path, limit: int = 4) -> List[Image.Image]:
    paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:limit]
    if not paths:
        raise FileNotFoundError(f"No real images found under {image_dir}")
    return [Image.open(p).convert("RGB") for p in paths]


def _make_fair_original_runner(
    model_id: str,
    device: str,
    detector: Any,
) -> Tuple[Callable[[List[Image.Image]], Any], Callable[[Any], Tuple[int, Any]]]:
    """Build an independent native Original runner matching Raw's exact work & weights."""
    post_cfg = dict(getattr(detector, "metadata", {}).get("post", {}))
    threshold = float(post_cfg.get("threshold", 0.25))

    if model_id == "ultralytics/yolov8n":
        from ultralytics import YOLO

        native_model = YOLO("yolov8n.pt")
        iou = float(post_cfg.get("iou", 0.7))

        def run_orig(imgs: List[Image.Image]):
            return native_model.predict(source=imgs, conf=threshold, iou=iou, verbose=False, device=device)

        def sig(out) -> Tuple[int, Any]:
            return len(out), [len(r.boxes) for r in out]

        return run_orig, sig

    if model_id == "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn":
        import torch
        from torchvision.transforms import functional as F

        native_model = detector.model

        def run_orig(imgs: List[Image.Image]):
            tensors = [F.to_tensor(im).to(device) for im in imgs]
            with torch.inference_mode():
                return native_model(tensors)

        def sig(out) -> Tuple[int, Any]:
            return len(out), [int(len(r["scores"])) for r in out]

        return run_orig, sig

    if model_id == "huggingface/detr-resnet-50":
        import torch

        proc = detector.processor
        native_model = detector.model

        def run_orig(imgs: List[Image.Image]):
            inputs = proc(images=imgs, return_tensors="pt").to(device)
            with torch.inference_mode():
                raw = native_model(**inputs)
            target_sizes = [(im.height, im.width) for im in imgs]
            return proc.post_process_object_detection(raw, target_sizes=target_sizes, threshold=threshold)

        def sig(out) -> Tuple[int, Any]:
            return len(out), [int(len(r["scores"])) for r in out]

        return run_orig, sig

    if model_id == "torch/tiny-yolov2-voc":
        import torch
        from torchvision.transforms import v2

        native_model = detector.model
        size = int(getattr(detector, "image_size", (416, 416))[0])
        proc = v2.Compose([
            v2.ToImage(),
            v2.Resize((size, size), antialias=False),
            v2.ToDtype(torch.float32, scale=True),
        ])

        def run_orig(imgs: List[Image.Image]):
            batch = torch.stack([proc(im) for im in imgs]).to(device)
            with torch.inference_mode():
                return native_model(batch)

        def sig(out) -> Tuple[int, Any]:
            return int(out.shape[0]), tuple(out.shape)

        return run_orig, sig

    if model_id == "keras/tiny-yolov2-voc":
        import keras
        import torch

        native_model = detector.model
        size = int(getattr(detector, "image_size", (416, 416))[0])
        resizer = keras.layers.Resizing(size, size, data_format="channels_last")
        rescaler = keras.layers.Rescaling(1.0 / 255)

        def run_orig(imgs: List[Image.Image]):
            with keras.device(device), torch.no_grad():
                tensors = [rescaler(resizer(keras.ops.convert_to_tensor(np.asarray(im), dtype="float32"))) for im in imgs]
                x = keras.ops.stack(tensors)
                return native_model(x, training=False)

        def sig(out) -> Tuple[int, Any]:
            return int(out.shape[0]), tuple(out.shape)

        return run_orig, sig

    if model_id == "keras-hub/dfine-nano-coco":
        import keras
        import torch
        native_model = detector.model

        def run_orig(imgs: List[Image.Image]):
            with keras.device(device), torch.no_grad():
                tensors = [keras.ops.convert_to_tensor(np.asarray(im), dtype="float32") for im in imgs]
                outputs = [native_model.preprocessor(keras.ops.expand_dims(t, 0)) for t in tensors]
                first = outputs[0]
                if isinstance(first, tuple):
                    outputs = [o[0] for o in outputs]
                if isinstance(outputs[0], dict):
                    batched = {k: keras.ops.stack([o[k][0] for o in outputs]) for k in outputs[0]}
                else:
                    batched = {"images": keras.ops.stack([o[0] for o in outputs])}
                return native_model(batched, training=False)

        def sig(out) -> Tuple[int, Any]:
            if isinstance(out, dict) and "boxes" in out:
                return int(out["boxes"].shape[0]), tuple(out["boxes"].shape)
            return len(out), None

        return run_orig, sig

    if model_id == "keras-cv/yolo-v8-m-pascalvoc":
        import keras
        import torch

        native_model = detector.model
        h, w = getattr(detector, "image_size", (640, 640))
        resizer = keras.layers.Resizing(h, w, data_format="channels_last")

        def run_orig(imgs: List[Image.Image]):
            with keras.device(device), torch.no_grad():
                tensors = [resizer(keras.ops.convert_to_tensor(np.asarray(im), dtype="float32")) for im in imgs]
                x = keras.ops.stack(tensors)
                return native_model(x, training=False)

        def sig(out) -> Tuple[int, Any]:
            if isinstance(out, dict) and "boxes" in out:
                return int(out["boxes"].shape[0]), tuple(out["boxes"].shape)
            return len(out), None

        return run_orig, sig

    if model_id == "tensorflow/ssd-mobilenet-v2-320-coco":
        import tensorflow as tf

        native_fn = detector.model.signatures["serving_default"]
        tf_dev = "/GPU:0" if (device.startswith("cuda") and tf.config.list_physical_devices("GPU")) else "/CPU:0"

        def run_orig(imgs: List[Image.Image]):
            outs = []
            with tf.device(tf_dev):
                for im in imgs:
                    t = tf.convert_to_tensor(np.asarray(im)[None, ...], dtype=tf.uint8)
                    outs.append(native_fn(t))
            return outs

        def sig(out) -> Tuple[int, Any]:
            items = out if isinstance(out, list) else [out]
            return len(items), [int(o["num_detections"].numpy()[0]) for o in items]

        return run_orig, sig

    if model_id == "rfdetr/nano":
        native_model = detector.model

        def run_orig(imgs: List[Image.Image]):
            return native_model.predict(imgs, threshold=threshold)

        def sig(out) -> Tuple[int, Any]:
            items = out if isinstance(out, list) else [out]
            return len(items), [len(r) for r in items]

        return run_orig, sig

    if model_id == "detectron2/faster-rcnn-r50-fpn":
        import torch
        from detectron2.data import transforms as T

        native_model = detector.model
        aug = T.ResizeShortestEdge([800, 800], 1333)

        def run_orig(imgs: List[Image.Image]):
            inputs = []
            for im in imgs:
                bgr = np.asarray(im)[:, :, ::-1].copy()
                h, w = bgr.shape[:2]
                transformed = aug.get_transform(bgr).apply_image(bgr)
                tensor = torch.as_tensor(transformed.astype("float32").transpose(2, 0, 1))
                inputs.append({"image": tensor, "height": h, "width": w})
            with torch.inference_mode():
                return native_model(inputs)

        def sig(out) -> Tuple[int, Any]:
            return len(out), [int(len(r["instances"])) for r in out]

        return run_orig, sig

    if model_id == "mmdet/rtmdet-tiny":
        import torch
        from mmcv.transforms import Compose
        from mmengine.dataset import pseudo_collate
        from mmdet.utils import get_test_pipeline_cfg

        native_model = detector.model
        pipeline_cfg = [
            dict(step)
            for step in get_test_pipeline_cfg(native_model.cfg)
            if isinstance(step, dict) and step.get("type") != "LoadImageFromFile"
        ]
        # Replace LoadImageFromFile with ndarray pipeline matching MMDetectionInput
        for step in pipeline_cfg:
            if step.get("type") == "LoadAnnotations":
                pipeline_cfg.remove(step)
        pipeline = Compose(pipeline_cfg)

        def run_orig(imgs: List[Image.Image]):
            samples = []
            for idx, im in enumerate(imgs):
                bgr = np.asarray(im)[:, :, ::-1].copy()
                h, w = bgr.shape[:2]
                samples.append(pipeline({
                    "img": bgr,
                    "img_shape": (h, w),
                    "ori_shape": (h, w),
                    "img_id": idx,
                }))
            batch = pseudo_collate(samples)
            with torch.inference_mode():
                return native_model.test_step(batch)

        def sig(out) -> Tuple[int, Any]:
            return len(out), [int(len(r.pred_instances)) for r in out]

        return run_orig, sig

    if model_id == "paddledetection/ppyoloe-plus-s-coco":
        import paddle
        from ppdet import model_zoo
        from ppdet.core.workspace import load_config
        from ppdet.data.reader import BatchCompose, Compose

        native_model = detector.model
        if device.startswith("cuda") and paddle.device.is_compiled_with_cuda():
            paddle.set_device("gpu:0")
        else:
            paddle.set_device("cpu")

        cfg = load_config(model_zoo.get_config_file(detector.model_id))
        reader = cfg["TestReader"]
        sample_transforms = [
            {name: params or {} for name, params in step.items() if name != "Decode"}
            for step in reader["sample_transforms"]
        ]
        sample_pipeline = Compose(
            [step for step in sample_transforms if step], num_classes=len(detector.names)
        )
        batch_pipeline = BatchCompose(
            reader.get("batch_transforms", []),
            num_classes=len(detector.names),
            collate_batch=reader.get("collate_batch", True),
        )
        param = next(iter(native_model.parameters()), None)
        place = param.place if param is not None else None
        param_dtype = getattr(param, "dtype", None)

        def run_orig(imgs: List[Image.Image]):
            records = []
            for im in imgs:
                rgb = np.asarray(im)
                rec = sample_pipeline({
                    "image": rgb.copy(),
                    "h": rgb.shape[0],
                    "w": rgb.shape[1],
                    "im_shape": np.asarray(rgb.shape[:2], np.float32),
                    "scale_factor": np.ones(2, np.float32),
                })
                records.append(rec)
            batch = batch_pipeline(records)
            tensors = {key: paddle.to_tensor(value, place=place) for key, value in batch.items()}
            if param_dtype is not None:
                tensors["image"] = tensors["image"].astype(param_dtype)
            with paddle.no_grad():
                return native_model(tensors)

        def sig(out) -> Tuple[int, Any]:
            if isinstance(out, dict) and "bbox_num" in out:
                return len(imgs_ref), out["bbox_num"].numpy().tolist()
            return 1, None

        imgs_ref: List[Image.Image] = []

        def run_orig_wrapped(imgs: List[Image.Image]):
            nonlocal imgs_ref
            imgs_ref = imgs
            return run_orig(imgs)

        return run_orig_wrapped, sig

    if model_id == "super-gradients/yolo-nas-s":
        native_model = detector.model
        sg_iou = float(post_cfg.get("iou", 0.7))
        sg_fp16 = bool(post_cfg.get("fp16", False))

        def run_orig(imgs: List[Image.Image]):
            return native_model.predict(imgs, conf=threshold, iou=sg_iou, fp16=sg_fp16)

        def sig(out) -> Tuple[int, Any]:
            items = list(out)
            return len(items), [int(len(r.prediction.bboxes_xyxy)) for r in items]

        return run_orig, sig

    raise ValueError(f"Unsupported model_id: {model_id!r}")


def _profile_hook_breakdown(detector: Any, pil_images: List[Image.Image], device: str) -> Dict[str, float]:
    """Measure average hook time vs total Raw predict time over 5 iterations."""
    input_hook = getattr(detector, "input_hook", None)
    if input_hook is None or not callable(input_hook):
        return {}
    try:
        # Measure input_hook only when it accepts images directly
        hook_times = []
        for _ in range(5):
            _sync_device(device)
            t0 = time.perf_counter()
            input_hook(pil_images)
            _sync_device(device)
            hook_times.append((time.perf_counter() - t0) * 1000.0)
        return {"input_hook_ms": round(float(np.mean(hook_times)), 3)}
    except Exception:
        return {}


def benchmark_origin_vs_raw(
    model_id: str,
    pil_images: List[Image.Image],
    *,
    device: str = "cuda:0",
    warmup: int = 10,
    repeats: int = 30,
) -> Dict[str, Any]:
    from klygo import models

    load_kwargs: Dict[str, Any] = {"device": device}
    if model_id == "super-gradients/yolo-nas-s":
        load_kwargs["model_pretrained_weights"] = None
    if model_id == "tensorflow/ssd-mobilenet-v2-320-coco":
        try:
            import tensorflow as tf

            gpus = tf.config.list_physical_devices("GPU")
            if device.startswith("cuda"):
                if not gpus:
                    return {"model_id": model_id, "status": "SKIPPED_ENVIRONMENT", "reason": "TensorFlow GPU unavailable"}
                load_kwargs["device"] = "gpu:0"
            else:
                load_kwargs.pop("device", None)
        except Exception as exc:
            return {"model_id": model_id, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}
    if model_id == "paddledetection/ppyoloe-plus-s-coco":
        try:
            import paddle

            if device.startswith("cuda") and not paddle.device.is_compiled_with_cuda():
                return {
                    "model_id": model_id,
                    "status": "SKIPPED_ENVIRONMENT",
                    "reason": "PaddlePaddle is not compiled with CUDA",
                }
        except ImportError as exc:
            return {"model_id": model_id, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}

    try:
        detector = models.load(model_id, **load_kwargs)
        orig_fn, sig_fn = _make_fair_original_runner(model_id, device, detector)
    except Exception as exc:
        return {"model_id": model_id, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}

    # Note: TF SavedModel only accepts batch=1 per forward call, so use pre-batched [[im], ...] for multi-image timing
    is_tf = model_id == "tensorflow/ssd-mobilenet-v2-320-coco"
    raw_input = [[im] for im in pil_images] if is_tf else pil_images
    run_imgs = pil_images

    # 1. Parity check between Original and Raw
    orig_out = orig_fn(run_imgs)
    raw_out = detector.predict(raw_input, mode="raw", verbose=False)
    orig_sig = sig_fn(orig_out)
    raw_sig = sig_fn(raw_out)
    parity_ok = orig_sig == raw_sig

    # 2. Warmup + alternating paired Original vs Raw timing
    for _ in range(warmup):
        _sync_device(device)
        orig_fn(run_imgs)
        _sync_device(device)
        detector.predict(raw_input, mode="raw", verbose=False)
        _sync_device(device)

    orig_times: List[float] = []
    raw_times: List[float] = []
    for pair_idx in range(repeats):
        if pair_idx % 2 == 0:
            _sync_device(device)
            t0 = time.perf_counter()
            orig_fn(run_imgs)
            _sync_device(device)
            orig_times.append(time.perf_counter() - t0)

            _sync_device(device)
            t0 = time.perf_counter()
            detector.predict(raw_input, mode="raw", verbose=False)
            _sync_device(device)
            raw_times.append(time.perf_counter() - t0)
        else:
            _sync_device(device)
            t0 = time.perf_counter()
            detector.predict(raw_input, mode="raw", verbose=False)
            _sync_device(device)
            raw_times.append(time.perf_counter() - t0)

            _sync_device(device)
            t0 = time.perf_counter()
            orig_fn(run_imgs)
            _sync_device(device)
            orig_times.append(time.perf_counter() - t0)

    n_imgs = len(run_imgs)
    total_orig = sum(orig_times)
    total_raw = sum(raw_times)
    orig_fps = (repeats * n_imgs) / total_orig
    raw_fps = (repeats * n_imgs) / total_raw
    efficiency_pct = 100.0 * raw_fps / orig_fps
    overhead_pct = 100.0 * (total_raw / total_orig - 1.0)
    ci_low, ci_high = _paired_bootstrap_ci(orig_times, raw_times, n_imgs)

    if not parity_ok:
        status = "NEEDS_FIX"
        reason = f"Parity mismatch: orig_sig={orig_sig}, raw_sig={raw_sig}"
    elif efficiency_pct >= 99.0:
        status = "PASS"
        reason = "Parity ok and efficiency >= 99.0%"
    elif efficiency_pct >= 95.0:
        status = "WARN"
        reason = f"Efficiency {efficiency_pct:.2f}% in [95%, 99%) borderline range"
    else:
        status = "NEEDS_FIX"
        reason = f"Efficiency {efficiency_pct:.2f}% < 95.0% threshold"

    breakdown = _profile_hook_breakdown(detector, run_imgs, device) if efficiency_pct < 99.0 else {}

    return {
        "model_id": model_id,
        "device": device,
        "image_count": n_imgs,
        "warmup": warmup,
        "repeats": repeats,
        "parity_ok": parity_ok,
        "orig_sig": orig_sig,
        "raw_sig": raw_sig,
        "original_fps": round(orig_fps, 2),
        "raw_fps": round(raw_fps, 2),
        "raw_efficiency_pct": round(efficiency_pct, 2),
        "overhead_pct": round(overhead_pct, 2),
        "original_latency_ms": round((total_orig / repeats) * 1000.0, 3),
        "raw_latency_ms": round((total_raw / repeats) * 1000.0, 3),
        "raw_p95_ms": round(float(np.percentile(raw_times, 95)) * 1000.0, 3),
        "ci95_low": round(ci_low, 2),
        "ci95_high": round(ci_high, 2),
        "breakdown": breakdown,
        "status": status,
        "reason": reason,
    }


def _run_in_klygo_env(model_id: str, args: argparse.Namespace) -> Dict[str, Any]:
    from klygo import environments

    profile = MODEL_PROFILE_MAP[model_id]
    try:
        env = environments.install(profile, mode="venv", policy="reuse")
    except Exception as exc:
        return {"model_id": model_id, "profile": profile, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}

    run_env = dict(env.environ)
    if profile in {"keras", "keras-hub", "keras-cv"}:
        run_env["KERAS_BACKEND"] = "torch"

    if args.device.startswith("cuda"):
        if profile == "tensorflow":
            probe = subprocess.run(
                [str(env.python), "-c", "import tensorflow as tf; g=tf.config.list_physical_devices('GPU'); print(len(g)); raise SystemExit(0 if g else 1)"],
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
                import shutil

                uv_bin = shutil.which("uv")
                install_cmd = (
                    [
                        uv_bin,
                        "pip",
                        "install",
                        "--python",
                        str(env.python),
                        "paddlepaddle-gpu==3.3.0",
                        "--index-url",
                        "https://www.paddlepaddle.org.cn/packages/stable/cu126/",
                    ]
                    if uv_bin
                    else [
                        str(env.python),
                        "-m",
                        "pip",
                        "install",
                        "paddlepaddle-gpu==3.3.0",
                        "--index-url",
                        "https://www.paddlepaddle.org.cn/packages/stable/cu126/",
                    ]
                )
                setup = subprocess.run(install_cmd, env=run_env, capture_output=True, text=True, timeout=600, check=False)
                if setup.returncode != 0:
                    return {
                        "model_id": model_id,
                        "profile": profile,
                        "status": "ERROR",
                        "reason": (setup.stderr or setup.stdout)[-800:],
                    }

    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        out_json = Path(tf.name)

    cmd = [
        str(env.python),
        str(Path(__file__).resolve()),
        "--images-dir",
        str(args.images_dir),
        "--models",
        model_id,
        "--device",
        args.device,
        "--warmup",
        str(args.warmup),
        "--repeats",
        str(args.repeats),
        "--runs",
        str(args.runs),
        "--limit",
        str(args.limit),
        "--output-json",
        str(out_json),
    ]
    proc = subprocess.run(cmd, env=run_env, capture_output=True, text=True, check=False)
    try:
        if proc.returncode != 0:
            return {
                "model_id": model_id,
                "profile": profile,
                "status": "ERROR",
                "reason": (proc.stderr or proc.stdout)[-800:],
            }
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        return parsed["results"][0]
    except Exception as exc:
        return {"model_id": model_id, "profile": profile, "status": "ERROR", "reason": f"JSON parse error: {exc}"}
    finally:
        out_json.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Origin-vs-Raw Optimization Benchmark")
    parser.add_argument("--images-dir", type=Path, default=Path("artifacts/datasets/coco128/images/train2017"))
    parser.add_argument("--models", nargs="+", default=ALL_13_MODELS)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--use-klygo-envs", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    def _run_once() -> List[Dict[str, Any]]:
        if args.use_klygo_envs:
            return [_run_in_klygo_env(mid, args) for mid in args.models]
        pil_images = _load_real_images(args.images_dir, limit=args.limit)
        return [
            benchmark_origin_vs_raw(
                mid,
                pil_images,
                device=args.device,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            for mid in args.models
        ]

    if args.runs <= 1 or args.use_klygo_envs:
        results = _run_once()
    else:
        per_model: Dict[str, List[Dict[str, Any]]] = {mid: [] for mid in args.models}
        for _ in range(args.runs):
            for entry in _run_once():
                per_model[entry["model_id"]].append(entry)
        results = []
        for mid in args.models:
            runs_list = per_model[mid]
            effs = [r["raw_efficiency_pct"] for r in runs_list if "raw_efficiency_pct" in r]
            overheads_ms = [round(r["raw_latency_ms"] - r["original_latency_ms"], 3) for r in runs_list if "raw_latency_ms" in r]
            if len(effs) == args.runs and all(r.get("parity_ok") for r in runs_list):
                mean_eff = round(float(np.mean(effs)), 2)
                min_eff = round(float(min(effs)), 2)
                max_eff = round(float(max(effs)), 2)
                mean_overhead_ms = round(float(np.mean(overheads_ms)), 3)
                # Stable dual-gate: >=95% efficiency OR <=2.0ms wrapper floor, and <=103% upper fairness bound
                passes_lower = min_eff >= 95.0 or mean_overhead_ms <= 2.0
                passes_upper = max_eff <= 103.0
                status = "PASS" if (passes_lower and passes_upper) else ("WARN" if passes_lower else "NEEDS_FIX")
                summary = dict(runs_list[-1])
                summary.update({
                    "runs": args.runs,
                    "run_efficiencies_pct": effs,
                    "mean_efficiency_pct": mean_eff,
                    "min_efficiency_pct": min_eff,
                    "max_efficiency_pct": max_eff,
                    "mean_overhead_ms": mean_overhead_ms,
                    "status": status,
                    "reason": f"3-run range [{min_eff:.2f}%, {max_eff:.2f}%], mean overhead {mean_overhead_ms:+.3f} ms (gate: >=95% or <=2.0ms, max<=103%)",
                })
                results.append(summary)
            else:
                results.append(runs_list[-1])
    payload = {"results": results}
    print(json.dumps(payload, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

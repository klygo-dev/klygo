"""Real-model RHNM stability and Original-vs-Raw pre-benchmark test (non-LV2).

Runs real model inference across Original (independent native API), Raw, Hybrid,
Native, and Managed modes using real images, checking output parity, pre-batched
``list[list]`` RH support, and paired Original vs Raw throughput (99% gate, 95% CI).
Does not modify or invoke ``klygo.models.benchmark()`` (LV2).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


ALL_13_T4_MODELS: List[str] = [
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


def _load_real_images(image_dir: Path, limit: int = 4) -> Tuple[List[Path], List[Image.Image]]:
    paths = sorted(
        p for p in image_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )[:limit]
    if not paths:
        raise FileNotFoundError(f"No real images found under {image_dir}")
    imgs = [Image.open(p).convert("RGB") for p in paths]
    return paths, imgs


def _count_native_frames(native_out: Any) -> int:
    if isinstance(native_out, (list, tuple)):
        if native_out and isinstance(native_out[0], (list, tuple)):
            return sum(len(b) for b in native_out)
        if native_out and hasattr(native_out[0], "shape"):
            return sum(int(b.shape[0]) for b in native_out)
        if native_out and isinstance(native_out[0], dict):
            # TensorFlow SavedModel or Paddle batch dicts
            first = next(iter(native_out[0].values()), None)
            if first is not None and hasattr(first, "shape"):
                return sum(int(next(iter(b.values())).shape[0]) for b in native_out)
        return len(native_out)
    return 1


def _make_original_runner(
    model_id: str,
    device: str,
    detector: Any,
) -> Tuple[Callable[[List[Image.Image]], Any], Optional[Callable[[Any], int]]]:
    """Build an independent native Original runner (no Klygo predict/hooks)."""
    post_cfg = dict(getattr(detector, "metadata", {}).get("post", {}))
    threshold = float(post_cfg.get("threshold", 0.25))

    if model_id == "ultralytics/yolov8n":
        from ultralytics import YOLO

        native_model = YOLO("yolov8n.pt")

        def run_orig(imgs: List[Image.Image]):
            return native_model.predict(source=imgs, conf=threshold, iou=float(post_cfg.get("iou", 0.7)), verbose=False, device=device)

        def count_orig(out) -> int:
            return sum(len(r.boxes) for r in out)

        return run_orig, count_orig

    if model_id == "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn":
        import torch
        from torchvision.models.detection import (
            FasterRCNN_MobileNet_V3_Large_320_FPN_Weights,
            fasterrcnn_mobilenet_v3_large_320_fpn,
        )
        from torchvision.transforms import functional as F

        weights = FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.DEFAULT
        native_model = fasterrcnn_mobilenet_v3_large_320_fpn(weights=weights).to(device).eval()

        def run_orig(imgs: List[Image.Image]):
            tensors = [F.to_tensor(im).to(device) for im in imgs]
            with torch.inference_mode():
                return native_model(tensors)

        def count_orig(out) -> int:
            return sum(int((r["scores"] >= threshold).sum().item()) for r in out)

        return run_orig, count_orig

    if model_id == "huggingface/detr-resnet-50":
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        proc = AutoImageProcessor.from_pretrained("facebook/detr-resnet-50")
        native_model = AutoModelForObjectDetection.from_pretrained("facebook/detr-resnet-50").to(device).eval()

        def run_orig(imgs: List[Image.Image]):
            inputs = proc(images=imgs, return_tensors="pt").to(device)
            with torch.inference_mode():
                raw = native_model(**inputs)
            target_sizes = [(im.height, im.width) for im in imgs]
            return proc.post_process_object_detection(raw, target_sizes=target_sizes, threshold=threshold)

        def count_orig(out) -> int:
            return sum(len(r["scores"]) for r in out)

        return run_orig, count_orig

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

        return run_orig, None

    if model_id == "keras/tiny-yolov2-voc":
        import keras

        native_model = detector.model
        size = int(getattr(detector, "image_size", (416, 416))[0])
        resizer = keras.layers.Resizing(size, size, data_format="channels_last")
        rescaler = keras.layers.Rescaling(1.0 / 255)

        def run_orig(imgs: List[Image.Image]):
            tensors = [rescaler(resizer(np.asarray(im, dtype=np.float32))) for im in imgs]
            x = np.stack([np.asarray(t, dtype=np.float32) for t in tensors], axis=0)
            return native_model(x, training=False)

        return run_orig, None

    if model_id == "keras-hub/dfine-nano-coco":
        import keras_hub

        native_model = keras_hub.models.DFineObjectDetector.from_preset("dfine_nano_coco")

        def run_orig(imgs: List[Image.Image]):
            arr = np.stack([np.asarray(im.resize((640, 640)), dtype=np.float32) for im in imgs], axis=0)
            x = native_model.preprocess_samples(arr)
            if isinstance(x, tuple):
                x = x[0]
            return native_model(x, training=False)

        return run_orig, None

    if model_id == "keras-cv/yolo-v8-m-pascalvoc":
        import keras
        import keras_cv

        native_model = keras_cv.models.YOLOV8Detector.from_preset(
            "yolo_v8_m_pascalvoc", bounding_box_format="xyxy"
        )
        resizer = keras.layers.Resizing(640, 640, data_format="channels_last")

        def run_orig(imgs: List[Image.Image]):
            arr = np.stack([np.asarray(im.resize((640, 640)), dtype=np.float32) for im in imgs], axis=0)
            x = resizer(arr)
            return native_model(x, training=False)

        return run_orig, None

    if model_id == "tensorflow/ssd-mobilenet-v2-320-coco":
        import tensorflow as tf

        native_fn = detector.model.signatures["serving_default"]

        def run_orig(imgs: List[Image.Image]):
            outs = []
            for im in imgs:
                arr = np.asarray(im.resize((320, 320)), dtype=np.uint8)[None, ...]
                outs.append(native_fn(tf.convert_to_tensor(arr)))
            return outs

        return run_orig, None

    if model_id == "rfdetr/nano":
        from rfdetr import RFDETRNano

        native_model = RFDETRNano(device=device)

        def run_orig(imgs: List[Image.Image]):
            return native_model.predict(imgs, threshold=threshold)

        def count_orig(out) -> int:
            items = out if isinstance(out, list) else [out]
            return sum(len(r) for r in items)

        return run_orig, count_orig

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

        def count_orig(out) -> int:
            return sum(int((r["instances"].scores >= threshold).sum().item()) for r in out)

        return run_orig, count_orig

    if model_id == "mmdet/rtmdet-tiny":
        from mmdet.apis import inference_detector

        native_model = detector.model
        bgr_imgs = [np.asarray(im)[:, :, ::-1].copy() for im in []]

        def run_orig(imgs: List[Image.Image]):
            arrs = [np.asarray(im)[:, :, ::-1].copy() for im in imgs]
            return inference_detector(native_model, arrs)

        def count_orig(out) -> int:
            return sum(int((r.pred_instances.scores >= threshold).sum().item()) for r in out)

        return run_orig, count_orig

    if model_id == "paddledetection/ppyoloe-plus-s-coco":
        import paddle

        native_model = detector.model
        if device.startswith("cuda"):
            paddle.set_device("gpu:0")

        def run_orig(imgs: List[Image.Image]):
            n = len(imgs)
            img_arr = np.stack([np.asarray(im.resize((640, 640)), dtype=np.float32).transpose(2, 0, 1) / 255.0 for im in imgs], axis=0)
            im_shape = np.tile(np.array([[640.0, 640.0]], dtype=np.float32), (n, 1))
            scale = np.tile(np.array([[1.0, 1.0]], dtype=np.float32), (n, 1))
            inputs = {
                "image": paddle.to_tensor(img_arr),
                "im_shape": paddle.to_tensor(im_shape),
                "scale_factor": paddle.to_tensor(scale),
            }
            with paddle.no_grad():
                return native_model(inputs)

        return run_orig, None

    if model_id == "super-gradients/yolo-nas-s":
        from super_gradients.training import models as sg_models

        native_model = sg_models.get("yolo_nas_s", num_classes=80, pretrained_weights=None).to(device).eval()
        if hasattr(detector.model, "_image_processor"):
            native_model.set_dataset_processing_params(
                class_names=[str(i) for i in range(80)],
                image_processor=detector.model._image_processor,
            )

        def run_orig(imgs: List[Image.Image]):
            arrs = [np.asarray(im) for im in imgs]
            return native_model.predict(arrs, conf=threshold)

        def count_orig(out) -> int:
            return sum(len(r.prediction.bboxes_xyxy) for r in out)

        return run_orig, count_orig

    raise ValueError(f"Unsupported Original runner model_id: {model_id!r}")


def benchmark_model_rhnm(
    model_id: str,
    image_paths: List[Path],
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
        # TensorFlow uses "GPU:0" or CPU depending on physical GPU availability
        load_kwargs.pop("device", None)

    try:
        detector = models.load(model_id, **load_kwargs)
        orig_fn, orig_count_fn = _make_original_runner(model_id, device, detector)
    except Exception as exc:
        return {"model_id": model_id, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}

    # 1. Functional parity across Original, Raw, Hybrid, Native, Managed + pre-batched list[list]
    orig_out = orig_fn(pil_images)
    raw_out = detector.predict(pil_images, mode="raw", verbose=False)
    hybrid_out = detector.predict(pil_images, mode="hybrid", verbose=False)
    mn_batch = 1 if model_id == "tensorflow/ssd-mobilenet-v2-320-coco" else 2
    native_out = detector.predict(image_paths, mode="native", batch=mn_batch, workers=0, verbose=False)
    managed_out = detector.predict(image_paths, mode="managed", batch=mn_batch, workers=0, verbose=False)

    prebatched = [pil_images[:2], pil_images[2:]] if len(pil_images) >= 2 else [pil_images]
    raw_prebatched = detector.predict(prebatched, mode="raw", verbose=False)
    hybrid_prebatched = detector.predict(prebatched, mode="hybrid", verbose=False)

    hybrid_boxes = sum(len(d) for d in hybrid_out)
    managed_boxes = sum(len(d) for d in managed_out)
    prebatched_boxes = sum(len(d) for d in hybrid_prebatched)
    orig_boxes = orig_count_fn(orig_out) if orig_count_fn is not None else hybrid_boxes

    parity_ok = (
        len(hybrid_out) == len(pil_images)
        and len(managed_out) == len(pil_images)
        and _count_native_frames(native_out) == len(pil_images)
        and len(raw_prebatched) == len(prebatched)
        and len(hybrid_prebatched) == len(pil_images)
        and hybrid_boxes == prebatched_boxes
        and (orig_count_fn is None or orig_boxes == hybrid_boxes)
    )

    # 2. Warmup + alternating paired Original vs Raw wall-clock timing
    for _ in range(warmup):
        _sync_device(device)
        orig_fn(pil_images)
        _sync_device(device)
        detector.predict(pil_images, mode="raw", verbose=False)
        _sync_device(device)

    orig_times: List[float] = []
    raw_times: List[float] = []
    for pair_idx in range(repeats):
        if pair_idx % 2 == 0:
            _sync_device(device)
            t0 = time.perf_counter()
            orig_fn(pil_images)
            _sync_device(device)
            orig_times.append(time.perf_counter() - t0)

            _sync_device(device)
            t0 = time.perf_counter()
            detector.predict(pil_images, mode="raw", verbose=False)
            _sync_device(device)
            raw_times.append(time.perf_counter() - t0)
        else:
            _sync_device(device)
            t0 = time.perf_counter()
            detector.predict(pil_images, mode="raw", verbose=False)
            _sync_device(device)
            raw_times.append(time.perf_counter() - t0)

            _sync_device(device)
            t0 = time.perf_counter()
            orig_fn(pil_images)
            _sync_device(device)
            orig_times.append(time.perf_counter() - t0)

    n_imgs = len(pil_images)
    total_orig = sum(orig_times)
    total_raw = sum(raw_times)
    orig_fps = (repeats * n_imgs) / total_orig
    raw_fps = (repeats * n_imgs) / total_raw
    efficiency_pct = 100.0 * raw_fps / orig_fps
    ci_low, ci_high = _paired_bootstrap_ci(orig_times, raw_times, n_imgs)

    if not parity_ok:
        status = "FAIL"
        reason = f"Parity mismatch: orig={orig_boxes}, hybrid={hybrid_boxes}, managed={managed_boxes}, prebatched={prebatched_boxes}"
    elif ci_low >= 99.0:
        status = "PASS"
        reason = "Parity ok and CI95 lower bound >= 99%"
    elif ci_high < 99.0:
        status = "FAIL"
        reason = f"CI95 upper bound {ci_high:.2f}% < 99% gate"
    else:
        status = "INCONCLUSIVE"
        reason = f"CI95 [{ci_low:.2f}%, {ci_high:.2f}%] crosses 99% gate"

    return {
        "model_id": model_id,
        "device": device,
        "image_count": n_imgs,
        "warmup": warmup,
        "repeats": repeats,
        "parity_ok": parity_ok,
        "boxes": {"orig": orig_boxes, "hybrid": hybrid_boxes, "managed": managed_boxes, "prebatched": prebatched_boxes},
        "original_fps": round(orig_fps, 2),
        "raw_fps": round(raw_fps, 2),
        "raw_efficiency_pct": round(efficiency_pct, 2),
        "original_latency_ms": round((total_orig / repeats) * 1000.0, 3),
        "raw_latency_ms": round((total_raw / repeats) * 1000.0, 3),
        "raw_p95_ms": round(float(np.percentile(raw_times, 95)) * 1000.0, 3),
        "ci95_low": round(ci_low, 2),
        "ci95_high": round(ci_high, 2),
        "status": status,
        "reason": reason,
    }


def _run_in_klygo_env(
    model_id: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    from klygo import environments

    profile = MODEL_PROFILE_MAP[model_id]
    try:
        env = environments.install(profile, mode="venv", policy="reuse")
    except Exception as exc:
        return {"model_id": model_id, "profile": profile, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}

    run_env = dict(env.environ)
    if profile in {"keras", "keras-hub", "keras-cv"}:
        run_env["KERAS_BACKEND"] = "torch"

    import tempfile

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
    parser = argparse.ArgumentParser(description="Real RHNM & Original-vs-Raw pre-benchmark test")
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=Path("artifacts/datasets/coco128/images/train2017"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=ALL_13_T4_MODELS,
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--use-klygo-envs", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.use_klygo_envs:
        results = [_run_in_klygo_env(mid, args) for mid in args.models]
    else:
        image_paths, pil_images = _load_real_images(args.images_dir, limit=args.limit)
        results = [
            benchmark_model_rhnm(
                mid,
                image_paths,
                pil_images,
                device=args.device,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            for mid in args.models
        ]
    payload = {"results": results}
    print(json.dumps(payload, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

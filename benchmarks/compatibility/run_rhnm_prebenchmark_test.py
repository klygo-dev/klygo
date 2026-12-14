"""Real-model RHNM stability and Original-vs-Raw pre-benchmark test (non-LV2).

Runs real model inference across Original (independent native API), Raw, Hybrid,
Native, and Managed modes using real images, checking output parity, pre-batched
``list[list]`` RH support, and paired Original vs Raw throughput (99% gate, 95% CI).
Does not modify or invoke ``klygo.models.benchmark()`` (LV2).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def _sync_device(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()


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


def _make_original_runner(model_id: str, device: str) -> Tuple[Callable[[List[Image.Image]], Any], Callable[[Any], int]]:
    """Build an independent native Original runner (no Klygo predict/hooks)."""
    if model_id == "ultralytics/yolov8n":
        from ultralytics import YOLO

        native_model = YOLO("yolov8n.pt")

        def run_orig(imgs: List[Image.Image]):
            return native_model.predict(source=imgs, conf=0.25, iou=0.7, verbose=False, device=device)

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
            return sum(int((r["scores"] >= 0.5).sum().item()) for r in out)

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
            return proc.post_process_object_detection(raw, target_sizes=target_sizes, threshold=0.5)

        def count_orig(out) -> int:
            return sum(len(r["scores"]) for r in out)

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

    try:
        orig_fn, orig_count_fn = _make_original_runner(model_id, device)
    except ImportError as exc:
        return {"model_id": model_id, "status": "SKIPPED_ENVIRONMENT", "reason": str(exc)}

    detector = models.load(model_id, device=device)

    # 1. Functional parity across Original, Raw, Hybrid, Native, Managed + pre-batched list[list]
    orig_out = orig_fn(pil_images)
    raw_out = detector.predict(pil_images, mode="raw", verbose=False)
    hybrid_out = detector.predict(pil_images, mode="hybrid", verbose=False)
    native_out = detector.predict(image_paths, mode="native", batch=2, workers=0, verbose=False)
    managed_out = detector.predict(image_paths, mode="managed", batch=2, workers=0, verbose=False)

    # Pre-batched list[list] in RH modes
    prebatched = [pil_images[:2], pil_images[2:]] if len(pil_images) >= 2 else [pil_images]
    raw_prebatched = detector.predict(prebatched, mode="raw", verbose=False)
    hybrid_prebatched = detector.predict(prebatched, mode="hybrid", verbose=False)

    orig_boxes = orig_count_fn(orig_out)
    hybrid_boxes = sum(len(d) for d in hybrid_out)
    managed_boxes = sum(len(d) for d in managed_out)
    prebatched_boxes = sum(len(d) for d in hybrid_prebatched)

    parity_ok = (
        len(hybrid_out) == len(pil_images)
        and len(managed_out) == len(pil_images)
        and len(native_out) == len(pil_images)
        and len(raw_prebatched) == len(prebatched)
        and len(hybrid_prebatched) == len(pil_images)
        and hybrid_boxes == managed_boxes == prebatched_boxes
        and orig_boxes == hybrid_boxes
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
        reason = f"Parity mismatch: orig={orig_boxes}, hybrid={hybrid_boxes}, managed={managed_boxes}"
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
        default=[
            "ultralytics/yolov8n",
            "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
            "huggingface/detr-resnet-50",
        ],
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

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

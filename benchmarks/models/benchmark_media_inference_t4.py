"""Wave 6 GPU (Tesla T4) benchmark for the Klygo media & inference refactor.

Compares Original SDK vs Klygo Native (flat per-image) vs Klygo Managed (+ restore)
with CUDA synchronization, throughput (img/s), p50/p95 latency, peak VRAM, parity,
and a (workers, prefetch) sweep on a 720p MP4 video pipeline.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import cv2 as cv
import numpy as np
import torch

from klygo import media, models, preprocessing as p


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def _measure(fn: Callable[[], int], *, warmup: int = 2, repeats: int = 5) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
        _sync()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    times_s: list[float] = []
    count = 0
    for _ in range(repeats):
        _sync()
        t0 = time.perf_counter()
        count = fn()
        _sync()
        times_s.append(time.perf_counter() - t0)
    med = statistics.median(times_s)
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    return {
        "items": count,
        "median_s": round(med, 4),
        "p50_ms": round(_percentile([t * 1000.0 for t in times_s], 50), 2),
        "p95_ms": round(_percentile([t * 1000.0 for t in times_s], 95), 2),
        "items_per_sec": round(count / med, 2),
        "peak_vram_mb": peak_vram_mb,
    }


def _prepare_data(root: Path, n_images: int = 64, n_video: int = 64) -> tuple[Path, Path]:
    img_dir = root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    base = rng.integers(30, 220, size=(480, 640, 3), dtype=np.uint8)
    # Draw high-contrast rectangles so models produce deterministic activations
    cv.rectangle(base, (80, 60), (260, 380), (20, 40, 230), -1)
    cv.rectangle(base, (340, 120), (560, 420), (230, 180, 30), -1)
    for i in range(n_images):
        frame = np.roll(base, shift=i * 2, axis=1)
        cv.imwrite(str(img_dir / f"img_{i:04d}.jpg"), frame, [cv.IMWRITE_JPEG_QUALITY, 90])

    vid_path = root / "clip_720p.mp4"
    base_hd = cv.resize(base, (1280, 720))
    writer = cv.VideoWriter(str(vid_path), cv.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    try:
        for i in range(n_video):
            writer.write(np.roll(base_hd, shift=i * 4, axis=1))
    finally:
        writer.release()
    return img_dir, vid_path


def _bench_ultralytics(img_dir: Path, vid_path: Path, device: str, batch: int, repeats: int) -> dict[str, Any]:
    det = models.load("ultralytics/yolov8n", device=device, verbose=False)
    # Pre-decoded BGR images for pure inference comparison (Original SDK vs Klygo Native vs Managed)
    with media.load(img_dir) as frames:
        bgr_list = [f.to_array(color="bgr") for f in frames]

    def orig_sdk() -> int:
        total = 0
        for i in range(0, len(bgr_list), batch):
            part = bgr_list[i : i + batch]
            res = det.model.predict(source=part, device=device, half=False, verbose=False, conf=0.25, iou=0.7)
            total += len(res)
        return total

    def klygo_native() -> int:
        res = det.predict(bgr_list, native=True, batch=batch, workers=0, prefetch=0, verbose=False)
        assert isinstance(res, list) and len(res) == len(bgr_list)
        return len(res)

    def klygo_managed() -> int:
        res = det.predict(bgr_list, native=False, batch=batch, workers=0, prefetch=0, verbose=False)
        assert len(res) == len(bgr_list)
        return len(res)

    # Parity check on first 8 images
    orig_8 = det.model.predict(source=bgr_list[:8], device=device, half=False, verbose=False, conf=0.25, iou=0.7)
    nat_8 = det.predict(bgr_list[:8], native=True, batch=4, workers=0, prefetch=0, verbose=False)
    man_8 = det.predict(bgr_list[:8], native=False, batch=4, workers=0, prefetch=0, verbose=False)
    parity_ok = (
        len(orig_8) == len(nat_8) == len(man_8) == 8
        and all(len(o.boxes) == len(n.boxes) == len(m) for o, n, m in zip(orig_8, nat_8, man_8))
    )

    # Video pipeline + workers/prefetch sweep + restore() check
    pipe = p.compose(p.resize((640, 480)))
    sweep = {}
    for w, pf in ((0, 0), (2, 0), (0, 2), (2, 2), (4, 2)):
        def run_video(w=w, pf=pf) -> int:
            with media.load(vid_path, stream=True) as frames:
                res = det.predict(pipe(frames), batch=batch, workers=w, prefetch=pf, verbose=False)
                n = 0
                for frame in res:
                    frame.restore()
                    assert frame.is_restored and frame.image_size == (1280, 720)
                    n += 1
                return n
        sweep[f"w{w}_p{pf}"] = _measure(run_video, warmup=1, repeats=max(2, repeats - 1))

    return {
        "model": "ultralytics/yolov8n",
        "parity_ok": parity_ok,
        "original_sdk": _measure(orig_sdk, warmup=2, repeats=repeats),
        "klygo_native": _measure(klygo_native, warmup=2, repeats=repeats),
        "klygo_managed": _measure(klygo_managed, warmup=2, repeats=repeats),
        "video_720p_sweep": sweep,
    }


def _bench_torchvision(img_dir: Path, device: str, batch: int, repeats: int) -> dict[str, Any]:
    det = models.load("torchvision/faster-rcnn-mobilenet-v3-large-320-fpn", device=device, verbose=False)
    with media.load(img_dir) as frames:
        bgr_list = [f.to_array(color="bgr") for f in frames]
        rgb_list = [f.to_array(color="rgb") for f in frames]

    def orig_sdk() -> int:
        total = 0
        with torch.inference_mode():
            for i in range(0, len(rgb_list), batch):
                part = rgb_list[i : i + batch]
                tensors = [
                    torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
                    for img in part
                ]
                out = det.model(tensors)
                total += len(out)
        return total

    def klygo_native() -> int:
        res = det.predict(bgr_list, native=True, batch=batch, workers=0, prefetch=0, verbose=False)
        assert isinstance(res, list) and len(res) == len(bgr_list)
        return len(res)

    def klygo_managed() -> int:
        res = det.predict(bgr_list, native=False, batch=batch, workers=0, prefetch=0, verbose=False)
        assert len(res) == len(bgr_list)
        return len(res)

    # Parity check on first 4 images
    with torch.inference_mode():
        t4 = [
            torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).to(device=device, dtype=torch.float32) / 255.0
            for img in rgb_list[:4]
        ]
        orig_4 = det.model(t4)
    nat_4 = det.predict(bgr_list[:4], native=True, batch=4, workers=0, prefetch=0, verbose=False)
    parity_ok = (
        len(orig_4) == len(nat_4) == 4
        and all(
            torch.allclose(o["boxes"], n["boxes"], atol=1e-4)
            for o, n in zip(orig_4, nat_4)
        )
    )

    return {
        "model": "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
        "parity_ok": parity_ok,
        "original_sdk": _measure(orig_sdk, warmup=2, repeats=repeats),
        "klygo_native": _measure(klygo_native, warmup=2, repeats=repeats),
        "klygo_managed": _measure(klygo_managed, warmup=2, repeats=repeats),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    sha = "unknown"
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        pass

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    with tempfile.TemporaryDirectory() as tmp:
        img_dir, vid_path = _prepare_data(Path(tmp))
        results: dict[str, Any] = {
            "sha": sha,
            "device": args.device,
            "gpu": gpu_name,
            "torch": torch.__version__,
            "batch": args.batch,
            "repeats": args.repeats,
            "benchmarks": {},
        }
        results["benchmarks"]["torchvision"] = _bench_torchvision(img_dir, args.device, args.batch, args.repeats)
        try:
            import ultralytics  # noqa: F401
            results["benchmarks"]["ultralytics"] = _bench_ultralytics(img_dir, vid_path, args.device, args.batch, args.repeats)
        except Exception as exc:
            results["benchmarks"]["ultralytics_skipped"] = str(exc)

    print("T4_BENCHMARK_JSON:" + json.dumps(results))


if __name__ == "__main__":
    main()

"""Focused A/B benchmark for Wave 1 (NumPy as internal pixel foundation).

Compares identical workloads on the same machine:
  A. Image folder decode + built-in preprocessing -> NumPy RGB array (100 x 1280x720 JPEG)
  B. Cached multi-view access: to_array(rgb, cache=True) + to_array(bgr, cache=True) + to_pil(cache=True)
  C. Video stream + built-in preprocessing -> NumPy RGB array (120 frames 1280x720 MP4)
  D. Intermediate PIL conversion counts (Image.open + Image.fromarray) on Workloads A and C.
"""

import argparse
import json
import statistics
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from klygo import media, preprocessing as p


def _prepare_dataset(root: Path, n_images: int = 100, n_video_frames: int = 120):
    img_dir = root / "images_720p"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base = rng.integers(0, 256, size=(720, 1280, 3), dtype=np.uint8)
    for i in range(n_images):
        frame = np.roll(base, shift=i * 3, axis=1)
        cv.imwrite(str(img_dir / f"img_{i:04d}.jpg"), frame, [cv.IMWRITE_JPEG_QUALITY, 90])

    video_path = root / "video_720p.mp4"
    writer = cv.VideoWriter(str(video_path), cv.VideoWriter_fourcc(*"mp4v"), 30.0, (1280, 720))
    try:
        for i in range(n_video_frames):
            frame = np.roll(base, shift=i * 5, axis=1)
            writer.write(frame)
    finally:
        writer.release()
    return img_dir, video_path


def _bench(fn, warmup: int = 1, repeats: int = 3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        count = fn()
        times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {
        "items": count,
        "median_s": round(med, 4),
        "min_s": round(min(times), 4),
        "max_s": round(max(times), 4),
        "items_per_sec": round(count / med, 2),
    }


def _count_pil_calls(fn):
    counts = {"open": 0, "fromarray": 0}
    orig_open = Image.open
    orig_fromarray = Image.fromarray

    def wrapped_open(*args, **kwargs):
        counts["open"] += 1
        return orig_open(*args, **kwargs)

    def wrapped_fromarray(*args, **kwargs):
        counts["fromarray"] += 1
        return orig_fromarray(*args, **kwargs)

    with patch("PIL.Image.open", side_effect=wrapped_open), patch("PIL.Image.fromarray", side_effect=wrapped_fromarray):
        fn()
    return counts


def run_suite(label: str, data_root: Path, repeats: int = 3):
    img_dir = data_root / "images_720p"
    video_path = data_root / "video_720p.mp4"
    pipe_img = p.compose(p.resize((640, 480)), p.center_crop((400, 400)))
    pipe_vid = p.resize((640, 480))

    def workload_a():
        with media.load(img_dir) as frames:
            n = 0
            for frame in frames:
                arr = pipe_img(frame).to_array(color="rgb")
                assert arr.shape == (400, 400, 3)
                n += 1
            return n

    def workload_b():
        with media.load(img_dir) as frames:
            n = 0
            for frame in frames[:40]:
                img = pipe_img(frame)
                rgb = img.to_array(color="rgb", cache=True)
                bgr = img.to_array(color="bgr", cache=True)
                pil = img.to_pil(cache=True)
                assert rgb.shape == bgr.shape == (400, 400, 3) and pil.size == (400, 400)
                n += 1
            return n

    def workload_c():
        with media.load(video_path, stream=True) as frames:
            processed = pipe_vid(frames)
            n = 0
            for frame in processed:
                arr = frame.to_array(color="rgb")
                assert arr.shape == (480, 640, 3)
                n += 1
            return n

    def workload_d():
        from klygo.models.detection.base import _prepared_batches

        with media.load(video_path, stream=True) as frames:
            n = 0
            for _part, prepared in _prepared_batches(frames, batch=8, workers=2, prefetch=2, input_format="bgr"):
                for arr in prepared:
                    assert arr.shape == (720, 1280, 3)
                    n += 1
            return n

    pil_a = _count_pil_calls(workload_a)
    pil_c = _count_pil_calls(workload_c)
    pil_d = _count_pil_calls(workload_d)

    results = {
        "label": label,
        "workload_a_images_720p": {**_bench(workload_a, warmup=1, repeats=repeats), "pil_calls": pil_a},
        "workload_b_cached_multiview": _bench(workload_b, warmup=1, repeats=repeats),
        "workload_c_video_stream_720p": {**_bench(workload_c, warmup=1, repeats=repeats), "pil_calls": pil_c},
        "workload_d_prepared_batches_video_bgr": {**_bench(workload_d, warmup=1, repeats=repeats), "pil_calls": pil_d},
    }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="wave1")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    if args.data_dir:
        root = Path(args.data_dir)
        if not (root / "images_720p").exists():
            _prepare_dataset(root)
        res = run_suite(args.label, root, repeats=args.repeats)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _prepare_dataset(root)
            res = run_suite(args.label, root, repeats=args.repeats)

    print("BENCHMARK_JSON:" + json.dumps(res))


if __name__ == "__main__":
    main()

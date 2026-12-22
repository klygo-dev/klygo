"""Paired YOLOv8n probe. Run with PYTHONPATH=. from the checkout being measured."""
import argparse
import hashlib
import json
import statistics
import subprocess
from collections import Counter
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
import ultralytics
from klygo import models


def decode(path):
    cap = cv2.VideoCapture(path)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--repeat", type=int, default=4)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--frames", type=int, default=300)
    args = p.parse_args()
    gpu = torch.cuda.get_device_name()
    if "L4" not in gpu.split() or min(args.batch, args.frames, args.repeat) < 1:
        p.error(f"Need L4 and positive counts, got {gpu}, {args}")
    path = str(args.video.resolve())
    frames = list(decode(path))
    if len(frames) != args.frames:
        raise ValueError(f"Decoded {len(frames)} frames, expected {args.frames}")
    detector = models.load("ultralytics/yolov8n", device="cuda:0", dtype="float16")
    weights = Path(detector.model.ckpt_path)
    origin = ultralytics.YOLO(str(weights)).to(device="cuda:0", dtype=torch.float16)
    opts = dict(detector.predict_options)
    signature = hashlib.sha256()
    for frame in frames:
        signature.update(frame)
    print(json.dumps(dict(
        sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        video=hashlib.sha256(args.video.read_bytes()).hexdigest(), pixels=signature.hexdigest(),
        shape=frames[0].shape, weights=hashlib.sha256(weights.read_bytes()).hexdigest(),
        harness=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda, cv2=cv2.__version__,
        ultralytics=ultralytics.__version__, options=opts, batch=args.batch,
        workers=4, prefetch=2, frames=args.frames), default=str), flush=True)

    hist = Counter()
    forward = detector.forward

    def counted(images, **kw):
        hist[len(images)] += 1
        result = forward(images=images, **kw)
        if probe == "N1":
            chunks = [x.boxes.data for x in result]
            packed = torch.cat(chunks) if len(chunks) > 1 else chunks[0]
            if packed.ndim != 2 or packed.shape[1] != 6:
                raise ValueError(packed.shape)
            packed.detach().cpu().numpy().astype(np.float64, copy=False)
        return result

    detector.forward = counted

    def upstream(source):
        images = decode(source) if isinstance(source, str) else source
        batch = []
        for img in images:
            batch.append(img)
            if len(batch) == args.batch:
                hist[len(batch)] += 1
                yield from origin.predict(source=batch, **opts)
                batch = []
        if batch:
            hist[len(batch)] += 1
            yield from origin.predict(source=batch, **opts)

    def run(source, check=False):
        hist.clear()
        rows, times = [], []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        stream = upstream(source) if probe == "O" else detector.predict(
            source, batch=args.batch, stream=True, native=probe.startswith("N"),
            workers=4, prefetch=2, verbose=False)
        try:
            for item in stream:
                if check:
                    data = item.boxes if probe.startswith("M") else item.boxes.data.cpu().numpy()
                    rows.append(data.copy())
                elif probe in ("M1", "M2"):
                    _ = item.boxes
                    if probe == "M2":
                        _ = item.image
                times.append(perf_counter())
        finally:
            stream.close()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        expected = Counter(min(args.batch, args.frames-i) for i in range(0, args.frames, args.batch))
        if hist != expected or len(times) != args.frames:
            raise RuntimeError((hist, expected, len(times)))
        gaps = np.diff([start, *times]) * 1000
        return rows, dict(fps=len(times)/elapsed, n=len(times), seconds=elapsed,
                          batch_hist=dict(hist), first_host_ms=gaps[0],
                          host_gap_p50_ms=float(np.median(gaps)),
                          host_gap_p95_p99_ms=np.percentile(gaps, [95, 99]).tolist(),
                          allocated=torch.cuda.max_memory_allocated(),
                          reserved=torch.cuda.max_memory_reserved())

    reference = None
    for name, source in [("mp4", path), ("ram", frames)]:
        for probe in ("O", "N0", "M0"):
            rows, _ = run(source, True)
            if reference is None:
                reference = rows
            for i, (a, b) in enumerate(zip(reference, rows)):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-4, err_msg=f"{name} {probe} {i}")
        print(json.dumps(dict(source=name, parity=True,
                              dtype=str(next(detector.model.model.parameters()).dtype),
                              boxes=sum(map(len, reference)))), flush=True)
        samples = {k: [] for k in ("O", "N0", "N1", "M0", "M1", "M2")}
        for rep in range(args.repeat):
            for probe in (samples if rep % 2 == 0 else reversed(samples)):
                _, metrics = run(source)
                samples[probe].append(metrics["fps"])
                print(json.dumps(dict(source=name, probe=probe, rep=rep, **metrics)), flush=True)
        print(json.dumps(dict(source=name, median={k: round(statistics.median(v), 3)
                                                   for k, v in samples.items()})), flush=True)


if __name__ == "__main__":
    main()

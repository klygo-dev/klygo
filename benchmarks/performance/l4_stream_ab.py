"""Run from each checkout with the same local video, weights and environment.

PYTHONPATH=. python benchmarks/performance/l4_stream_ab.py clip.mp4 --batch 16
Use a fresh process per revision. Output is JSON lines on stdout.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", default="ultralytics/yolov8n")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=6)
    args = parser.parse_args()
    if args.repeat < 2 or args.batch < 1 or not args.source.is_file():
        parser.error("Provide a local video, positive batch and at least two repeats")
    import torch
    import numpy as np
    from klygo import models

    gpu = torch.cuda.get_device_name(0)
    if "L4" not in gpu.split():
        raise RuntimeError(f"Expected NVIDIA L4, found {gpu}")
    model = models.load(args.model, device="cuda:0", dtype="float16")
    source = str(args.source.resolve())
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    with args.source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print(json.dumps(dict(commit=rev, gpu=gpu, video_sha256=digest,
                          model=args.model, batch=args.batch, torch=torch.__version__)))

    def run(native, check=False):
        torch.cuda.synchronize()
        start = time.perf_counter()
        stream = model.predict(source, batch=args.batch, stream=True, native=native,
                               workers=4, prefetch=2, verbose=False)
        count = 0
        rows = []
        try:
            for frame in stream:
                if count == 0:
                    torch.cuda.synchronize()
                    first = time.perf_counter() - start
                if check:
                    if native:
                        data = frame.boxes.data.detach().cpu().numpy()
                    else:
                        coords = frame.xyxy if hasattr(frame, "xyxy") else frame.boxes
                        data = np.column_stack((np.asarray(coords).reshape(-1, 4),
                                                frame.scores, frame.class_ids))
                    rows.append(data.copy())
                count += 1
        finally:
            stream.close()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not count:
            raise RuntimeError("Video produced no frames")
        return rows, dict(frames=count, fps=count / elapsed, ttff_ms=first * 1000)

    reference, _ = run(True, True)
    actual, _ = run(False, True)
    if len(actual) != len(reference):
        raise AssertionError("Frame count differs")
    for i, (a, b) in enumerate(zip(reference, actual)):
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4, err_msg=f"frame {i}")
    samples = {"native": [], "managed": []}
    for i in range(args.repeat):
        for native in ((True, False) if i % 2 == 0 else (False, True)):
            name = "native" if native else "managed"
            _, result = run(native)
            if result["frames"] != len(reference):
                raise AssertionError("Frame count changed")
            samples[name].append(result["fps"])
            print(json.dumps(dict(path=name, repeat=i, **result)), flush=True)
    print(json.dumps({"median_fps": {k: statistics.median(v) for k, v in samples.items()}}))


if __name__ == "__main__":
    main()

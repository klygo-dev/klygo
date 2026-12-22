"""L4 YOLO JPEG, visualization and flushed video consumer checks."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import cv2
import numpy as np
import torch
from klygo import media, models
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default="yolov8n", choices=("yolov8n", "yolo11n"))
    parser.add_argument("--frames", type=int, default=37)
    args = parser.parse_args()
    gpu = torch.cuda.get_device_name()
    if "L4" not in gpu.split() or args.frames < 1:
        raise ValueError((gpu, args.frames))
    detector = models.load("ultralytics/" + args.model, device="cuda:0", dtype="float16")
    weights = Path(detector.model.ckpt_path)
    upstream = YOLO(str(weights)).to(device="cuda:0", dtype=torch.float16)
    calls = []
    forward = detector.forward

    def counted(images, **kwargs):
        calls.append(len(images))
        return forward(images=images, **kwargs)

    detector.forward = counted
    with tempfile.TemporaryDirectory() as tmp:
        paths, frames, hashes = [], [], []
        cap = cv2.VideoCapture(str(args.video))
        try:
            for i in range(args.frames):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Missing frame {i}")
                path = Path(tmp) / f"{i:04}.jpg"
                if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    raise OSError(path)
                paths.append(str(path))
                frames.append(cv2.imread(str(path)))
                hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        finally:
            cap.release()
        print(json.dumps(dict(sha=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                         text=True).strip(),
                              model=args.model, gpu=gpu, frames=len(paths),
                              weights=hashlib.sha256(weights.read_bytes()).hexdigest(),
                              jpeg_hashes=hashes, options=detector.predict_options), default=str))
        for batch in (1, 16):
            expected = [len(paths[i:i+batch]) for i in range(0, len(paths), batch)]
            references = []
            for i in range(0, len(paths), batch):
                outputs = upstream.predict(source=frames[i:i+batch], **detector.predict_options)
                references.extend(o.boxes.data.cpu().numpy().copy() for o in outputs)
            for mode in ("native", "stream", "packed", "plot", "write"):
                calls.clear()
                writer = None
                target = str(Path(tmp) / "rendered.mp4")
                torch.cuda.synchronize()
                start = time.perf_counter()
                sources = [media.LazyImage(path) for path in paths]
                outputs = detector.predict(sources, native=mode == "native", packed=mode == "packed",
                                           stream=mode != "packed", batch=batch, workers=4,
                                           prefetch=2, verbose=False)
                count = 0
                try:
                    for i, output in enumerate(outputs):
                        if mode == "native":
                            actual = output.boxes.data.cpu().numpy()
                        else:
                            actual = output.boxes
                            np.testing.assert_array_equal(output.image, frames[i])
                        np.testing.assert_allclose(actual, references[i], atol=1e-4, rtol=0)
                        if mode in ("plot", "write"):
                            rendered = output.plot()
                            if mode == "write":
                                if writer is None:
                                    h, w = rendered.shape[:2]
                                    writer = cv2.VideoWriter(target, cv2.VideoWriter_fourcc(*"mp4v"),
                                                             30, (w, h))
                                    if not writer.isOpened():
                                        raise RuntimeError("MP4 writer unavailable")
                                writer.write(rendered)
                        count += 1
                finally:
                    if writer is not None:
                        writer.release()
                    if hasattr(outputs, "close"):
                        outputs.close()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if count != len(paths) or calls != expected:
                    raise AssertionError((count, calls))
                if mode == "write":
                    reader = cv2.VideoCapture(target)
                    written = 0
                    while reader.grab():
                        written += 1
                    reader.release()
                    if written != count:
                        raise AssertionError(written)
                print(json.dumps(dict(mode=mode, batch=batch, delivered=count, forwards=len(calls),
                                      seconds_with_checks=elapsed, parity=True,
                                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),
                      flush=True)


if __name__ == "__main__":
    main()

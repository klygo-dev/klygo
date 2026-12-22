"""Exercise streaming lifetime on a repeated file with bounded sample storage."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import threading

import numpy as np
import psutil

from klygo import models


class Empty(models.Detector):
    def __init__(self):
        super().__init__(backend="Custom", model_id="lifetime")

    def forward(self, images, prompt=None, native=False):
        return [{"boxes": []} for _ in images]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--model", default="empty")
    p.add_argument("--frames", type=int, default=10000)
    p.add_argument("--batch", type=int, default=16)
    args = p.parse_args()
    if min(args.frames, args.batch) < 1:
        p.error("frames and batch must be positive")
    torch = None
    if args.model == "empty":
        model = Empty()
    else:
        import torch
        model = models.load(args.model, device="cuda:0", dtype="float16")
    proc = psutil.Process()
    count = epochs = 0
    first = pixels = None
    print(json.dumps(dict(sha=subprocess.check_output(["git", "rev-parse", "HEAD"],
          text=True).strip(), model=args.model, batch=args.batch, frames=args.frames)), flush=True)
    while count < args.frames:
        stream = model.predict(args.video, stream=True, workers=4, prefetch=2,
                               batch=args.batch, verbose=False)
        before = count
        try:
            for frame in stream:
                if frame.frame_index != count - before:
                    raise AssertionError("missing or reordered frame")
                if first is None:
                    first, pixels = frame, frame.image.copy()
                count += 1
                if count == args.frames or (epochs % 5 == 0 and count - before == 17):
                    break
        finally:
            stream.close()
            stream.close()
        if count == before or model._active_stream is not None:
            raise RuntimeError("empty video or active stream after close")
        np.testing.assert_array_equal(first.image, pixels)
        epochs += 1
        del stream, frame
        gc.collect()
        live = [t.name for t in threading.enumerate() if t.name.startswith("klygo-batch-")]
        if live:
            raise RuntimeError(live)
        row = dict(epoch=epochs, frames=count, rss=proc.memory_info().rss,
                   threads=proc.num_threads(), batch_threads=len(live))
        if torch is not None:
            torch.cuda.synchronize()
            row.update(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved())
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

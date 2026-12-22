"""Isolated W04/W10 experiments. No change to public buffer ownership or sync policy."""
from time import perf_counter
import json
import statistics

import cv2
import numpy as np


def scratch():
    image = np.random.default_rng(42).integers(0, 256, (1080, 1920, 3), np.uint8)
    results = {}
    for name, source in (("contiguous", image), ("crop", image[:, 5:-5]),
                         ("reverse", image[:, ::-1])):
        expected = cv2.cvtColor(source, cv2.COLOR_BGR2RGB)
        buffer = np.empty_like(expected)
        times = {"alloc": [], "reuse": []}
        for rep in range(8):
            for mode in times if rep % 2 == 0 else reversed(times):
                dst = buffer if mode == "reuse" else None
                start = perf_counter()
                for _ in range(40):
                    rgb = cv2.cvtColor(source, cv2.COLOR_BGR2RGB, dst=dst)
                times[mode].append((perf_counter()-start)*25000)
                np.testing.assert_array_equal(rgb, expected)
                if dst is not None:
                    assert np.shares_memory(rgb, dst)
        # A processor retaining a view prevents reuse until it releases it.
        retained = buffer.view()
        cv2.cvtColor(np.zeros_like(source), cv2.COLOR_BGR2RGB, dst=buffer)
        assert not np.array_equal(retained, expected)
        results[name] = times
    return results


def transfers():
    import torch

    if "L4" not in torch.cuda.get_device_name().split():
        raise RuntimeError("expected L4")
    copy_stream = torch.cuda.Stream()
    results = {}
    for count in (0, 1, 32, 300):
        # Separate source tensors make stale references and bad ordering visible.
        data = [torch.full((count, 6), i, device="cuda", dtype=torch.float32)
                for i in range(128)]
        slots = [torch.empty((count, 6), pin_memory=True) for _ in range(2)]
        events = [(torch.cuda.Event(), torch.cuda.Event()) for _ in slots]

        def window(asynchronous):
            pending = []
            output = []

            def finish():
                slot, source, event = pending.pop(0)
                event.synchronize()
                output.append(slots[slot].numpy().astype(np.float64))

            torch.cuda.synchronize()
            start = perf_counter()
            try:
                for i, tensor in enumerate(data):
                    source = tensor + 1
                    if not asynchronous:
                        output.append(source.cpu().numpy().astype(np.float64))
                        continue
                    if len(pending) == len(slots):
                        finish()
                    index = i % len(slots)
                    ready, done = events[index]
                    ready.record(torch.cuda.current_stream())
                    with torch.cuda.stream(copy_stream):
                        copy_stream.wait_event(ready)
                        slots[index].copy_(source, non_blocking=True)
                        source.record_stream(copy_stream)
                        done.record(copy_stream)
                    pending.append((index, source, done))
                while pending:
                    finish()
            finally:
                copy_stream.synchronize()
            torch.cuda.synchronize()
            elapsed = (perf_counter()-start)*1e6/len(data)
            assert len(output) == len(data)
            for i, rows in enumerate(output):
                assert rows.shape == (count, 6) and (rows == i+1).all()
            return elapsed

        times = {"sync": [], "async": []}
        window(True)
        window(False)
        for rep in range(8):
            for mode in times if rep % 2 == 0 else reversed(times):
                times[mode].append(window(mode == "async"))
        results[count] = times
    return results


if __name__ == "__main__":
    import sys
    cv2.setNumThreads(1)
    for experiment in [scratch] if "--cpu" in sys.argv else [scratch, transfers]:
        raw = experiment()
        print(json.dumps(dict(experiment=experiment.__name__, samples_us=raw,
                              median_us={k: {mode: round(statistics.median(v), 3)
                                             for mode, v in times.items()}
                                         for k, times in raw.items()})), flush=True)

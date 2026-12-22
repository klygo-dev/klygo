"""Summarize complete paired l4_probe JSONL files without pooling cases."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
            if line.startswith("{")]
    header = rows[0]
    for source in ("mp4", "ram"):
        tests = [r for r in rows if r.get("source") == source]
        if not any(r.get("parity") is True for r in tests):
            raise ValueError(f"{source}: missing parity")
        samples = {}
        for row in tests:
            if "rep" not in row:
                continue
            key = row["probe"], row["rep"]
            if key in samples or row["n"] != header["frames"] or row["fps"] <= 0:
                raise ValueError(f"invalid measurement {key}")
            samples[key] = row
        reps = sorted(rep for probe, rep in samples if probe == "O")
        modes = ("O", "N0", "N1", "M0", "M1", "M2")
        if (len(reps) < 2 or reps != list(range(len(reps)))
                or set(samples) != {(m, r) for m in modes for r in reps}
                or not any("median" in row for row in tests)):
            raise ValueError(f"{source}: incomplete or unpaired sample set")
        fps = {}
        for mode in modes:
            series = [samples[mode, r] for r in reps]
            fps[mode] = np.array([s["fps"] for s in series])
            if not np.all(np.isfinite(fps[mode])):
                raise ValueError("non-finite FPS")
        report = dict(sha=header["sha"], source=source, batch=header["batch"], pairs=len(reps),
                      fps={m: round(float(np.median(x)), 3) for m, x in fps.items()})
        managed = [samples["M0", r] for r in reps]
        if all("host_gap_p50_ms" in s for s in managed):
            report["median_host_gap_p50_ms"] = round(float(np.median(
                [s["host_gap_p50_ms"] for s in managed])), 3)
        report["median_host_gap_p95_p99_ms"] = np.median(
            [s["host_gap_p95_p99_ms"] for s in managed], axis=0).round(3).tolist()
        report["median_first_ms"] = round(float(np.median([s["first_host_ms"] for s in managed])), 3)
        report["peak_allocated_bytes"] = max(s["allocated"] for s in managed)
        for left, right, goal in (("N0", "O", .98), ("M0", "O", .97), ("M0", "N0", .98)):
            ratios = fps[left] / fps[right]
            draws = np.random.default_rng(42).choice(ratios, (10000, len(reps)))
            lo, hi = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
            status = "PASS" if lo >= goal else "BELOW_TARGET" if hi < goal else "INCONCLUSIVE"
            report[f"{left}/{right}"] = dict(status=status, threshold=goal,
                 median=round(float(np.median(ratios)), 4), ci95=[round(float(x), 4) for x in (lo, hi)])
        yield report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    for path in parser.parse_args().logs:
        for record in summarize(path):
            print(json.dumps(record, allow_nan=False))

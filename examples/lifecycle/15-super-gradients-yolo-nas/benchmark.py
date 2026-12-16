"""Stage 7: Short real-model benchmark verification for SuperGradientsYOLONASDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "super-gradients/yolo-nas-s"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resume_info = files.load(BASE_ROOT / "runs" / "resume_result.json", verbose=False)
    run_dir = files.path(resume_info["run_dir"])
    detector = models.load(MODEL_ID, weights=run_dir, device=device)

    stats = detector.benchmark(TEST_IMAGE, iterations=3, warmup=1, verbose=False)
    assert isinstance(stats, dict) and stats.get("fps", 0) > 0, f"Invalid benchmark stats: {stats}"

    summary = {
        "model_id": MODEL_ID,
        "device": device,
        "interpreter": sys.executable,
        "stats": stats,
    }
    files.save(BASE_ROOT / "runs" / "benchmark_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

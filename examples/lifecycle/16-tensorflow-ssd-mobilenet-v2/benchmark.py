"""Stage 7: Short real-model benchmark verification for TensorFlowSSDMobileNetV2Detect."""

import json
import sys

import tensorflow as tf

from klygo import files, models

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "tensorflow/ssd-mobilenet-v2-320-coco"


def main() -> None:
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    detector = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)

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

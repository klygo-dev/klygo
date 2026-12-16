"""Stage 4: Fresh-process native Ultralytics resume from interrupted epoch 1 to epoch 2."""

import json

import torch
from ultralytics import YOLO

from klygo import files, reports

SLUG = "03-ultralytics-yolo"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"
    assert files.is_file(last_pt), f"Expected interrupted checkpoint from train.py at {last_pt}"

    before_ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    assert before_ckpt.get("optimizer") is not None, "Interrupted checkpoint must contain optimizer state"
    epoch_before = before_ckpt.get("epoch")

    native = YOLO(str(last_pt))
    native.train(resume=True)

    report = reports.load(TRAIN_OUTPUT, format="yolo")
    assert report["history"]["epoch"] == [1, 2], f"Expected resumed epochs [1, 2], got {report['history']['epoch']}"
    assert files.is_file(TRAIN_OUTPUT / "weights" / "best.pt")

    summary = {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "epoch_index_before_resume": epoch_before,
        "history_epochs": report["history"]["epoch"],
        "best_epoch": report["best_epoch"],
        "best_metrics": report["best_metrics"],
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

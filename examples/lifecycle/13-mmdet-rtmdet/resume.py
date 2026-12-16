"""Stage 4: Fresh-process MMDetection MMEngine Runner resume (epoch 1 -> 2)."""

import json

from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.runner import Runner
import torch

from klygo import files

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    register_all_modules()
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    cfg = Config.fromfile(str(TRAIN_OUTPUT / "training_config.py"))
    cfg.work_dir = str(TRAIN_OUTPUT.resolve())
    cfg.train_cfg.max_epochs = 2
    cfg.resume = True
    cfg.dump(str(TRAIN_OUTPUT / "training_config.py"))

    Runner.from_cfg(cfg).train()

    assert files.is_file(TRAIN_OUTPUT / "epoch_2.pth")
    summary = {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "epoch_before_resume": 1,
        "epoch_after_resume": 2,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

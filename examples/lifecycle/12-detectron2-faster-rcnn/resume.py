"""Stage 4: Fresh-process Detectron2 DefaultTrainer resume (iter 2 -> 4)."""

import json

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
import torch

from klygo import files

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(
            dataset_name,
            tasks=("bbox",),
            distributed=False,
            output_dir=output_folder or str(files.path(cfg.OUTPUT_DIR) / "evaluation"),
        )


def main() -> None:
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    for split in ("train", "val"):
        register_coco_instances(
            f"klygo_d2_{split}",
            {},
            str(COCO_DATASET / f"annotations/instances_{split}.json"),
            str(COCO_DATASET / "images"),
        )
    DatasetCatalog.get("klygo_d2_train")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_cfg()
    cfg.merge_from_file(str(TRAIN_OUTPUT / "training_config.yaml"))
    cfg.MODEL.DEVICE = device
    cfg.SOLVER.MAX_ITER = 4
    cfg.SOLVER.CHECKPOINT_PERIOD = 2
    cfg.TEST.EVAL_PERIOD = 2
    cfg.OUTPUT_DIR = str(TRAIN_OUTPUT.resolve())

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=True)
    iter_before = trainer.start_iter
    trainer.train()

    assert iter_before >= 2, f"Expected start_iter >= 2 on resume, got {iter_before}"
    assert trainer.iter >= 3, f"Expected trainer.iter >= 3 after resume, got {trainer.iter}"

    summary = {
        "device": device,
        "iter_before_resume": iter_before,
        "iter_after_resume": trainer.iter + 1,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

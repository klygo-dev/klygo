"""Stage 3: Native Detectron2 DefaultTrainer training (2 iters) with COCOEvaluator."""

import json

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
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
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(COCO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    datasets.convert(
        source=YOLO_DATASET,
        target=COCO_DATASET,
        src_format="yolo",
        dst_format="coco",
        mode="preserve",
    )

    files.mkdir(TRAIN_OUTPUT)
    for split in ("train", "val"):
        register_coco_instances(
            f"klygo_d2_{split}",
            {},
            str(COCO_DATASET / f"annotations/instances_{split}.json"),
            str(COCO_DATASET / "images"),
        )

    DatasetCatalog.get("klygo_d2_train")
    names = MetadataCatalog.get("klygo_d2_train").thing_classes

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_cfg()
    architecture = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    cfg.merge_from_file(model_zoo.get_config_file(architecture))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(architecture)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(names)
    cfg.MODEL.DEVICE = device
    cfg.DATASETS.TRAIN = ("klygo_d2_train",)
    cfg.DATASETS.TEST = ("klygo_d2_val",)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = 0.00025
    cfg.SOLVER.MAX_ITER = 2
    cfg.SOLVER.STEPS = ()
    cfg.SOLVER.CHECKPOINT_PERIOD = 2
    cfg.TEST.EVAL_PERIOD = 2
    cfg.OUTPUT_DIR = str(TRAIN_OUTPUT.resolve())

    with (TRAIN_OUTPUT / "training_config.yaml").open("w", encoding="utf-8") as stream:
        stream.write(cfg.dump())
    files.save(
        TRAIN_OUTPUT / "klygo-checkpoint.json",
        {"names": dict(enumerate(names)), "model_config": "training_config.yaml"},
        overwrite=True,
        verbose=False,
    )

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

    assert files.is_file(TRAIN_OUTPUT / "model_final.pth")
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    assert files.is_file(TRAIN_OUTPUT / "metrics.json")

    summary = {
        "device": device,
        "names": dict(enumerate(names)),
        "max_iter": cfg.SOLVER.MAX_ITER,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Stage 3: Native MMDetection MMEngine Runner training (epoch 1) with CocoMetric."""

import json

import mmdet
from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.runner import Runner
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    register_all_modules()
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

    annotations = files.load(COCO_DATASET / "annotations/instances_train.json", verbose=False)
    names = tuple(category["name"] for category in annotations["categories"])
    files.mkdir(TRAIN_OUTPUT)

    base_cfg = files.path(mmdet.__file__).parent / ".mim" / "configs" / "rtmdet" / "rtmdet_tiny_8xb32-300e_coco.py"
    cfg = Config.fromfile(str(base_cfg))
    cfg.work_dir = str(TRAIN_OUTPUT.resolve())
    cfg.launcher = "none"
    cfg.default_scope = "mmdet"
    cfg.model.bbox_head.num_classes = len(names)

    train_pipeline = [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="Resize", scale=(320, 320), keep_ratio=True),
        dict(type="RandomFlip", prob=0.5),
        dict(type="Pad", size=(320, 320), pad_val=dict(img=(114, 114, 114))),
        dict(type="PackDetInputs"),
    ]
    val_pipeline = [
        dict(type="LoadImageFromFile"),
        dict(type="Resize", scale=(320, 320), keep_ratio=True),
        dict(type="Pad", size=(320, 320), pad_val=dict(img=(114, 114, 114))),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(
            type="PackDetInputs",
            meta_keys=("img_id", "img_path", "ori_shape", "img_shape", "scale_factor"),
        ),
    ]
    for split, training in (("train", True), ("val", False), ("test", False)):
        dataset = dict(
            type="CocoDataset",
            data_root=str(COCO_DATASET.resolve()),
            ann_file=f"annotations/instances_{split}.json",
            data_prefix=dict(img="images/"),
            metainfo=dict(classes=names),
            pipeline=train_pipeline if training else val_pipeline,
            test_mode=not training,
            filter_cfg=dict(filter_empty_gt=False) if training else None,
        )
        cfg[f"{split}_dataloader"] = dict(
            batch_size=2 if training else 1,
            num_workers=0,
            persistent_workers=False,
            sampler=dict(type="DefaultSampler", shuffle=training),
            dataset=dataset,
        )
        if not training:
            cfg[f"{split}_evaluator"] = dict(
                type="CocoMetric",
                ann_file=str((COCO_DATASET / f"annotations/instances_{split}.json").resolve()),
                metric="bbox",
                format_only=False,
            )

    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=1, val_interval=1)
    cfg.param_scheduler = [
        dict(
            type="CosineAnnealingLR",
            T_max=2,
            eta_min=0.00001,
            begin=0,
            end=2,
            by_epoch=True,
        )
    ]
    cfg.custom_hooks = []
    cfg.default_hooks.logger.interval = 1
    cfg.default_hooks.checkpoint.update(interval=1, save_best="coco/bbox_mAP", rule="greater")
    cfg.resume = False
    cfg.dump(str(TRAIN_OUTPUT / "training_config.py"))

    Runner.from_cfg(cfg).train()

    assert files.is_file(TRAIN_OUTPUT / "epoch_1.pth")
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    scalars = sorted(files.find(TRAIN_OUTPUT, "scalars.json", recursive=True))
    assert scalars, f"Expected scalars.json in {TRAIN_OUTPUT}"

    summary = {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "names": dict(enumerate(names)),
        "epoch": 1,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

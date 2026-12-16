"""Stage 4: Fresh-process SuperGradients Trainer resume (epoch 1 -> 2)."""

import json

from super_gradients import Trainer, setup_device
from super_gradients.training import models as sg_models
from super_gradients.training.dataloaders.dataloaders import (
    coco_detection_yolo_format_train,
    coco_detection_yolo_format_val,
)
from super_gradients.training.losses import PPYoloELoss
from super_gradients.training.metrics import DetectionMetrics_050_095
from super_gradients.training.models.detection_models.pp_yolo_e import (
    PPYoloEPostPredictionCallback,
)
import torch

from klygo import files

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
CKPT_ROOT = BASE_ROOT / "runs" / "sg"


def main() -> None:
    train_info = files.load(BASE_ROOT / "runs" / "train_result.json", verbose=False)
    prev_run = files.path(train_info["run_dir"])
    resume_ckpt = prev_run / "ckpt_latest.pth"
    assert files.is_file(resume_ckpt), f"Missing resume checkpoint: {resume_ckpt}"

    classes = train_info["classes"]
    use_cuda = torch.cuda.is_available()
    device_str = "cuda" if use_cuda else "cpu"
    setup_device(device=device_str, multi_gpu="OFF", num_gpus=1 if use_cuda else 0)

    dataset_options = {
        "data_dir": str(YOLO_DATASET.resolve()),
        "classes": classes,
        "input_dim": (320, 320),
    }
    loader_options = {"batch_size": 2, "num_workers": 0, "drop_last": False}
    train_loader = coco_detection_yolo_format_train(
        dataset_params={**dataset_options, "images_dir": "images/train", "labels_dir": "labels/train"},
        dataloader_params=loader_options,
    )
    val_loader = coco_detection_yolo_format_val(
        dataset_params={**dataset_options, "images_dir": "images/val", "labels_dir": "labels/val"},
        dataloader_params=loader_options,
    )

    model = sg_models.get("yolo_nas_s", num_classes=len(classes), pretrained_weights=None)
    model.set_dataset_processing_params(**val_loader.dataset.get_dataset_preprocessing_params())

    trainer = Trainer(experiment_name="yolo-nas", ckpt_root_dir=str(CKPT_ROOT.resolve()))
    training_params = dict(
        max_epochs=2,
        resume_path=str(resume_ckpt.resolve()),
        initial_lr=0.0001,
        lr_mode="cosine",
        optimizer="AdamW",
        optimizer_params=dict(weight_decay=0.0001),
        mixed_precision=False,
        average_best_models=False,
        loss=PPYoloELoss(use_static_assigner=False, num_classes=len(classes), reg_max=16),
        valid_metrics_list=[
            DetectionMetrics_050_095(
                score_thres=0.1,
                top_k_predictions=300,
                num_cls=len(classes),
                normalize_targets=True,
                post_prediction_callback=PPYoloEPostPredictionCallback(
                    score_threshold=0.01,
                    nms_top_k=1000,
                    max_predictions=300,
                    nms_threshold=0.7,
                ),
            )
        ],
        metric_to_watch="mAP@0.50:0.95",
        greater_metric_to_watch_is_better=True,
    )
    trainer.train(
        model=model,
        training_params=training_params,
        train_loader=train_loader,
        valid_loader=val_loader,
    )

    resumed_dir = files.path(trainer.checkpoints_dir_path)
    assert files.is_file(resumed_dir / "ckpt_latest.pth")
    ckpt_file = (
        resumed_dir / "ckpt_best.pth"
        if files.is_file(resumed_dir / "ckpt_best.pth")
        else resumed_dir / "ckpt_latest.pth"
    )

    summary = {
        "device": "cuda:0" if use_cuda else "cpu",
        "resumed_from": str(resume_ckpt.resolve()),
        "run_dir": str(resumed_dir.resolve()),
        "checkpoint": str(ckpt_file.resolve()),
        "epoch_after_resume": 2,
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

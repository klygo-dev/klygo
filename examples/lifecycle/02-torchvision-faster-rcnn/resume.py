"""Stage 4: Fresh-process resume from epoch 1 to epoch 2 for FasterRCNNDetect."""

import json

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.transforms import Compose, ToTensor

from klygo import files, training

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def train_step(model, batch, *, criterion, device):
    """Convert native COCO annotations to Faster R-CNN training targets."""
    images, targets = [], []
    for image, annotations in batch:
        boxes = torch.tensor(
            [annotation["bbox"] for annotation in annotations],
            dtype=torch.float32,
            device=device,
        ).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        labels = torch.tensor(
            [annotation["category_id"] for annotation in annotations],
            dtype=torch.int64,
            device=device,
        )
        images.append(image.to(device))
        targets.append({"boxes": boxes, "labels": labels})
    losses = model(images, targets)
    return {**losses, "loss": sum(losses.values()), "num_samples": len(images)}


def main() -> None:
    resume_ckpt = TRAIN_OUTPUT / "weights" / "last.pth"
    assert files.is_file(resume_ckpt), f"Expected checkpoint from train.py at {resume_ckpt}"

    before_ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    epoch_before = before_ckpt.get("epoch")
    step_before = before_ckpt.get("global_step", 0)

    epochs, batch, size = 2, 2, 128
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    amp = device.startswith("cuda")

    torch.manual_seed(42)
    processor = Compose([ToTensor()])
    dataset = CocoDetection(
        root=str(COCO_DATASET / "images"),
        annFile=str(COCO_DATASET / "annotations/instances_train.json"),
        transform=processor,
    )
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, collate_fn=list, num_workers=0)
    names = {cid: category["name"] for cid, category in dataset.coco.cats.items()}
    model_config = {"min_size": size, "max_size": size}

    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=max(names) + 1,
        **model_config,
    ).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    report = training.torch.train(
        model,
        loader,
        optimizer,
        scheduler=scheduler,
        train_step=train_step,
        epochs=epochs,
        device=device,
        amp=amp,
        monitor="train/loss",
        mode="min",
        clip_grad=10.0,
        resume=resume_ckpt,
        output=TRAIN_OUTPUT,
        verbose=False,
    )

    after_ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    epoch_after = after_ckpt.get("epoch")
    step_after = after_ckpt.get("global_step", 0)
    assert report["history"]["epoch"] == [1, 2], f"Expected [1, 2], got {report['history']['epoch']}"
    assert epoch_before == 1 and epoch_after == 2
    assert step_after > step_before
    assert "optimizer" in after_ckpt and after_ckpt["optimizer"]["state"]

    summary = {
        "device": device,
        "epoch_before_resume": epoch_before,
        "epoch_after_resume": epoch_after,
        "step_before_resume": step_before,
        "step_after_resume": step_after,
        "history_epochs": report["history"]["epoch"],
        "train_loss_history": report["history"]["train/loss"],
        "best_epoch": report["best_epoch"],
        "best_metrics": report["best_metrics"],
        "scheduler_last_epoch": (after_ckpt.get("scheduler") or {}).get("last_epoch"),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

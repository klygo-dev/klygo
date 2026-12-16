"""Stage 4: Fresh-process resume from epoch 1 to epoch 2 for TorchTinyYOLOV2Detect."""

from functools import partial
import json

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.transforms import Compose, Resize, ToTensor

from klygo import files, models, training

SLUG = "01-torch-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def region_loss(logits, targets, anchors, size):
    """Anchor assignment, xy/wh regression, objectness BCE and class CE on logits."""
    logits = logits.float()
    batch, height, width, _count, _channels = logits.shape
    target = torch.zeros_like(logits)
    occupied = set()
    for b, objects in enumerate(targets):
        for box, cid in zip(objects["boxes"], objects["labels"]):
            center = (box[:2] + box[2:]) / 2 / size * logits.new_tensor([width, height])
            wh = (box[2:] - box[:2]) / size * logits.new_tensor([width, height])
            if torch.any(wh <= 0):
                raise ValueError("Training boxes must have positive area")
            cell = center.floor().long()
            col, row = int(cell[0]), int(cell[1])
            overlap = torch.minimum(anchors, wh).prod(-1)
            quality = overlap / (anchors.prod(-1) + wh.prod() - overlap)
            candidates = quality.argsort(descending=True).tolist()
            anchor = next(
                (a for a in candidates if (b, row, col, a) not in occupied), None
            )
            if anchor is None:
                raise ValueError("More objects occupy one grid cell than available anchors")
            occupied.add((b, row, col, anchor))
            target[b, row, col, anchor, :2] = center - cell
            target[b, row, col, anchor, 2:4] = (wh / anchors[anchor]).log()
            target[b, row, col, anchor, 4] = 1
            target[b, row, col, anchor, 5 + int(cid)] = 1
    positive = target[..., 4].bool()
    objectness = F.binary_cross_entropy_with_logits(
        logits[..., 4], target[..., 4], reduction="none"
    )
    objectness = (objectness * torch.where(positive, 5.0, 0.5)).mean()
    if positive.any():
        xy = F.mse_loss(logits[..., :2][positive].sigmoid(), target[..., :2][positive])
        wh = F.mse_loss(logits[..., 2:4][positive], target[..., 2:4][positive])
        classes = F.cross_entropy(
            logits[..., 5:][positive], target[..., 5:][positive].argmax(-1)
        )
    else:
        xy = wh = classes = logits.sum() * 0
    return {"objectness": objectness, "xy": xy, "wh": wh, "classification": classes}


def train_step(model, batch, *, criterion, device, processor, category_ids, size):
    """Resize images and boxes together; map native categories to zero-based IDs."""
    images, targets = [], []
    for image, annotations in batch:
        width, height = image.size
        boxes = torch.tensor(
            [annotation["bbox"] for annotation in annotations],
            dtype=torch.float32,
            device=device,
        ).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        boxes *= boxes.new_tensor([size / width, size / height] * 2)
        targets.append(
            {
                "boxes": boxes,
                "labels": torch.tensor(
                    [category_ids[annotation["category_id"]] for annotation in annotations],
                    dtype=torch.int64,
                    device=device,
                ),
            }
        )
        images.append(processor(image).to(device))
    logits = model(torch.stack(images))
    losses = region_loss(logits, targets, model.anchors, size)
    return {**losses, "loss": sum(losses.values()), "num_samples": len(images)}


def main() -> None:
    resume_ckpt = TRAIN_OUTPUT / "weights" / "last.pth"
    assert files.is_file(resume_ckpt), f"Expected checkpoint from train.py at {resume_ckpt}"

    before_ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
    epoch_before = before_ckpt.get("epoch")

    epochs, batch, size = 2, 2, 64
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    # TinyYOLOV2 uses -inf ConstantPad2d before stride-1 MaxPool2d; use FP32 for stable gradients.
    amp = False

    torch.manual_seed(42)
    dataset = CocoDetection(
        str(COCO_DATASET / "images"),
        str(COCO_DATASET / "annotations/instances_train.json"),
    )
    category_ids = {cid: index for index, cid in enumerate(sorted(dataset.coco.cats))}
    names = {index: dataset.coco.cats[cid]["name"] for cid, index in category_ids.items()}
    processor = Compose([Resize((size, size), antialias=False), ToTensor()])
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, collate_fn=list, num_workers=0)

    detector = models.load(
        "torch/tiny-yolov2-voc",
        weights=None,
        class_names=names,
        image_size=size,
        device=device,
    )
    model = detector.model
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    step = partial(train_step, processor=processor, category_ids=category_ids, size=size)

    report = training.torch.train(
        model,
        loader,
        optimizer,
        scheduler=scheduler,
        train_step=step,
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
    step_before = before_ckpt.get("global_step", 0)
    step_after = after_ckpt.get("global_step", 0)
    assert report["history"]["epoch"] == [1, 2], f"Expected resumed epochs [1, 2], got {report['history']['epoch']}"
    assert epoch_after == 2 and epoch_before == 1, f"Expected epoch 1 -> 2, got {epoch_before} -> {epoch_after}"
    assert step_after > step_before, f"Expected global_step to advance: {step_before} -> {step_after}"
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

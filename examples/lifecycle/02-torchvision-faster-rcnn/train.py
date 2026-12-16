"""Stage 3: Native Torchvision Faster R-CNN training (epoch 1) via training.torch.train."""

import hashlib
import json

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.transforms import Compose, ToTensor

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files, training

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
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


def dataset_fingerprint(root) -> str:
    digest = hashlib.sha256()
    for path in sorted(files.find(root, "*", recursive=True)):
        if files.is_file(path):
            rel = str(path.relative_to(root)).replace("\\", "/")
            digest.update(rel.encode("utf-8"))
            digest.update(files.hash(path, algorithm="sha256").encode("utf-8"))
    return digest.hexdigest()


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(COCO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    fp = dataset_fingerprint(YOLO_DATASET)
    datasets.convert(
        source=YOLO_DATASET,
        target=COCO_DATASET,
        src_format="yolo",
        dst_format="coco",
        mode="preserve",
    )

    epochs, batch, size = 1, 2, 128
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

    # Faster R-CNN reserves class ID 0 for background; COCO foreground IDs start at 1.
    names = {cid: category["name"] for cid, category in dataset.coco.cats.items()}
    assert 0 not in names and sorted(names.keys()) == [1, 2], f"Expected foreground IDs [1, 2], got {names}"

    model_config = {"min_size": size, "max_size": size}
    metadata = {
        "backend": "Torchvision",
        "task": "Object-Detection",
        "model_id": "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
        "names": names,
        "model_config": model_config,
    }
    model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=max(names) + 1,
        **model_config,
    ).to(device)
    before = [param.detach().cpu().clone() for param in model.parameters()]

    optimizer = torch.optim.SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    report = training.torch.train(
        model,
        loader,
        optimizer,
        scheduler=scheduler,
        train_step=train_step,
        metadata=metadata,
        epochs=epochs,
        device=device,
        amp=amp,
        monitor="train/loss",
        mode="min",
        clip_grad=10.0,
        output=TRAIN_OUTPUT,
        verbose=False,
    )

    after = [param.detach().cpu() for param in model.parameters()]
    weight_delta = sum(float((a - b).abs().sum()) for a, b in zip(after, before))
    assert weight_delta > 0.0, "Model parameters did not update during training"
    assert files.is_file(TRAIN_OUTPUT / "weights/best.pth")
    assert files.is_file(TRAIN_OUTPUT / "weights/last.pth")
    assert files.is_file(TRAIN_OUTPUT / "results.csv")

    summary = {
        "dataset_sha256": fp,
        "device": device,
        "amp": amp,
        "names": names,
        "num_classes_with_bg": max(names) + 1,
        "epochs_completed": report["history"]["epoch"],
        "best_epoch": report["best_epoch"],
        "best_metrics": report["best_metrics"],
        "weight_delta": round(weight_delta, 6),
        "artifacts": sorted(p.name for p in files.list_entries(TRAIN_OUTPUT)),
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

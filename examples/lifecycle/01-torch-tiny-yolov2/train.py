"""Stage 3: Native PyTorch training (epoch 1) for TorchTinyYOLOV2Detect via training.torch.train."""

from functools import partial
import hashlib
import json

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CocoDetection
from torchvision.transforms import Compose, Resize, ToTensor

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files, models, training

SLUG = "01-torch-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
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

    epochs, batch, size = 1, 2, 64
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
    before = [param.detach().cpu().clone() for param in model.parameters()]

    metadata = {
        "backend": "PyTorch",
        "task": "Object-Detection",
        "model_id": "torch/tiny-yolov2-voc",
        "names": names,
        "model_config": {"anchors": model.anchors.tolist(), "num_classes": len(names)},
        "preprocessing": {"image_size": size},
    }
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    step = partial(train_step, processor=processor, category_ids=category_ids, size=size)

    report = training.torch.train(
        model,
        loader,
        optimizer,
        scheduler=scheduler,
        train_step=step,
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

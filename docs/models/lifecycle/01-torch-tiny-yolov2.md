# Lifecycle Guide 01: `TorchTinyYOLOV2Detect` (`torch`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `TorchTinyYOLOV2Detect` (`klygo/models/detection/detectors/torch_tiny_yolov2.py`) |
| Representative Model ID | `torch/tiny-yolov2-voc` (1 registered variant) |
| Environment Profile | `torch` (`Python >= 3.11`, `torch>=2.7,<3.0`, `torchvision>=0.22,<1.0`, `pycocotools`) |
| Report Format | `torch` (`results.csv`, `args.yaml`, `train.log`) |
| Weights Source | Random initialization (`weights=None`); no pretrained weights are downloaded |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, Linux `6.6.159+`) |
| Training Precision | FP32 (`amp=False`; see Known Notes below) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated virtual environment under `artifacts/lifecycle/01-torch-tiny-yolov2/` with `uv` (no manual `pip install` steps inside later stages). Stages 2 through 7 must be executed with the isolated interpreter printed by Stage 1:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/01-torch-tiny-yolov2/environment.py

# Stages 2-7 (isolated torch environment Python)
ENV_PY=artifacts/lifecycle/01-torch-tiny-yolov2/environments/torch/bin/python
$ENV_PY examples/lifecycle/01-torch-tiny-yolov2/inference.py
$ENV_PY examples/lifecycle/01-torch-tiny-yolov2/train.py
$ENV_PY examples/lifecycle/01-torch-tiny-yolov2/resume.py
$ENV_PY examples/lifecycle/01-torch-tiny-yolov2/reload.py
$ENV_PY examples/lifecycle/01-torch-tiny-yolov2/report.py
$ENV_PY examples/lifecycle/01-torch-tiny-yolov2/benchmark.py
```

On Windows, use `artifacts\lifecycle\01-torch-tiny-yolov2\environments\torch\Scripts\python.exe`.

---

## Stage 1: Environment Provisioning

- **Purpose**: Create an isolated `torch` environment (`torch`, `torchvision`, `pycocotools`, core `klygo`), run `env.check()`, and probe `TinyYOLOV2` instantiation.
- **Output**: `artifacts/lifecycle/01-torch-tiny-yolov2/environment_info.json`
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/environment.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'torch' environment for TorchTinyYOLOV2Detect."""

import json
import subprocess

from klygo import environments, files

SLUG = "01-torch-tiny-yolov2"
PROFILE = "torch"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import importlib.metadata, json, sys, torch, torchvision, pycocotools, klygo; "
        "from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2; "
        "m = TinyYOLOV2([[1.08, 1.19], [3.42, 4.41], [6.63, 11.38], [9.42, 5.11], [16.62, 10.52]], num_classes=2); "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
        "'pycocotools': importlib.metadata.version('pycocotools'), "
        "'cuda_available': torch.cuda.is_available(), "
        "'tiny_yolov2_params': sum(p.numel() for p in m.parameters()), "
        "'klygo_file': klygo.__file__"
        "}))"
    )
    proc = subprocess.run(
        [str(env.python), "-c", probe],
        env=env.environ,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])

    summary = {
        "slug": SLUG,
        "profile": PROFILE,
        "root": str(ENV_ROOT.resolve()),
        "python": str(env.python),
        "version": env.version,
        "check_ok": report["ok"],
        "issues": report["issues"],
        "probe": info,
    }
    files.save(ENV_ROOT / "environment_info.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))
    print("\nRun the next stages with this isolated interpreter:")
    for script in ("inference.py", "train.py", "resume.py", "reload.py", "report.py", "benchmark.py"):
        print(f'  "{env.python}" examples/lifecycle/{SLUG}/{script}')


if __name__ == "__main__":
    main()
```

---

## Stage 2: Native & Klygo Inference

- **Purpose**: Compare direct native `detector.model(inputs)` against Klygo `raw`, `hybrid`, `native`, `managed`, `batch=2`, `stream=True`, and `packed=True` modes, plus native PIL and Klygo `plot()`/`save()` visualizations.
- **Output**: `artifacts/lifecycle/01-torch-tiny-yolov2/runs/infer_native.png`, `infer_klygo.png`, `inference_result.json`
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/inference.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/inference.py)

```python
"""Stage 2: Native PyTorch and Klygo inference verification for TorchTinyYOLOV2Detect.

Note: torch/tiny-yolov2-voc has no pretrained weight download; weights=None
initializes random parameters to verify the full execution and output contracts.
"""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "01-torch-tiny-yolov2"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"


def _make_sample_image(path):
    files.mkdir(path.parent)
    img = Image.new("RGB", (128, 128), (24, 32, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle((18, 22, 62, 66), fill=(220, 40, 40))
    draw.rectangle((70, 56, 112, 108), fill=(40, 210, 60))
    media.save(path, img, verbose=False)
    return path


def main() -> None:
    files.mkdir(RUN_ROOT)
    sample_a = _make_sample_image(RUN_ROOT / "infer_sample_a.png")
    sample_b = _make_sample_image(RUN_ROOT / "infer_sample_b.png")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(42)
    detector = models.load(
        "torch/tiny-yolov2-voc",
        weights=None,
        image_size=64,
        device=device,
    )
    detector.warmup()

    # 1. Native PyTorch direct forward on the same input image
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_tensor = detector.input_hook([pil_img], model=detector.model)
    with torch.no_grad():
        native_out = detector.model(native_tensor)

    # 2. Klygo inference across Raw, Hybrid, Native, Managed, Batch=2, Stream, Packed
    raw_out = detector.predict(pil_img, mode="raw", verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.0, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.0, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.0, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.0, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.0, verbose=False)

    assert tuple(raw_out.shape) == tuple(native_out.shape), f"Raw shape mismatch: {raw_out.shape} vs {native_out.shape}"
    assert torch.allclose(raw_out, native_out, atol=1e-5), "Raw output diverges from native model(inputs)"
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 3. Native visualization (PIL on decoded boxes) and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    native_canvas = pil_img.copy()
    draw = ImageDraw.Draw(native_canvas)
    w, h = native_canvas.size
    dense = native_out[0].detach().cpu()
    scores_per_box, class_ids = dense[:, 4:].max(dim=-1)
    top_idx = scores_per_box.argsort(descending=True)[:3]
    for idx in top_idx.tolist():
        x1, y1, x2, y2 = dense[idx, :4].tolist()
        draw.rectangle((x1 * w, y1 * h, x2 * w, y2 * h), outline=(255, 215, 0), width=2)
    media.save(native_vis_path, native_canvas, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (128, 128)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (128, 128)

    result = {
        "model_id": "torch/tiny-yolov2-voc",
        "device": device,
        "weights_source": "random_init (no pretrained weights)",
        "num_classes": len(detector.names),
        "native_shape": list(native_out.shape),
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=2", "stream", "packed"],
        "managed_boxes": len(managed_out[0]),
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 3: Native Training (Epoch 1)

- **Purpose**: Generate the deterministic 2-class smoke dataset (`red_object`, `green_object`, plus background), convert YOLO to COCO via `datasets.convert()`, train 1 epoch via `training.torch.train()`, and verify finite loss, real parameter updates, and full checkpoint artifacts.
- **Output**: `artifacts/lifecycle/01-torch-tiny-yolov2/runs/train_run/{args.yaml, results.csv, train.log, weights/best.pth, weights/last.pth}`
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/train.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/train.py)

```python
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
```

---

## Stage 4: Fresh-Process Resume (Epoch 1 -> 2)

- **Purpose**: Resume from `weights/last.pth` in a fresh Python process, confirming epoch (`1 -> 2`), `global_step` (`2 -> 4`), optimizer state, scheduler state, and preserved epoch-1 history in `results.csv`. To start a new run without overwriting previous outputs, pass a different `output` directory.
- **Input**: `artifacts/lifecycle/01-torch-tiny-yolov2/runs/train_run/weights/last.pth`
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/resume.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/resume.py)

```python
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
```

---

## Stage 5: Checkpoint & Run-Directory Reload

- **Purpose**: Reload from the run directory, `weights/best.pth`, and `weights/last.pth` in a fresh process without manually passing `class_names`, verify exact numerical parity with native `TinyYOLOV2`, render visualizations, and verify that missing weights raise `FileNotFoundError`.
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/reload.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and checkpoints."""

import json

from PIL import ImageDraw
import torch

from klygo import files, media, models
from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2

SLUG = "01-torch-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_ckpt = TRAIN_OUTPUT / "weights" / "best.pth"
    last_ckpt = TRAIN_OUTPUT / "weights" / "last.pth"

    # 1. Reload from run directory (auto-resolves best.pth and names without manual class_names)
    det_dir = models.load("torch/tiny-yolov2-voc", weights=TRAIN_OUTPUT, device=device)
    det_best = models.load("torch/tiny-yolov2-voc", weights=best_ckpt, device=device)
    det_last = models.load("torch/tiny-yolov2-voc", weights=last_ckpt, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pth: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.pth: {det_last.names}"

    # 2. Native PyTorch reload from best.pth and parity check with Klygo reload
    raw_ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    native_model = TinyYOLOV2(**raw_ckpt["model_config"])
    native_model.load_state_dict(raw_ckpt["state_dict"])
    native_model.to(device).eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    inputs = det_dir.input_hook([pil_img], model=det_dir.model)
    with torch.no_grad():
        native_out = native_model(inputs)
    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", verbose=False)
    klygo_raw_best = det_best.predict(pil_img, mode="raw", verbose=False)
    assert torch.allclose(klygo_raw_dir, native_out, atol=1e-5)
    assert torch.allclose(klygo_raw_best, native_out, atol=1e-5)

    # 3. Managed inference & visualization after reload
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    dense = native_out[0].detach().cpu()
    top_idx = dense[:, 4:].max(dim=-1).values.argsort(descending=True)[:2]
    for idx in top_idx.tolist():
        x1, y1, x2, y2 = dense[idx, :4].tolist()
        draw.rectangle((x1 * w, y1 * h, x2 * w, y2 * h), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    # 4. Negative check: missing checkpoint must raise (never silently fall back to random init)
    missing_error = None
    try:
        models.load("torch/tiny-yolov2-voc", weights=BASE_ROOT / "runs" / "does_not_exist.pth", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None, "Expected error when loading missing weights path"

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "weights/best.pth", "weights/last.pth"],
        "dir_matches_native": True,
        "best_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 6: Training Report & Charts

- **Purpose**: Load the resumed `results.csv` via `reports.load(..., format="torch")`, build a Rich summary table via `utils.tabulate()`, and render `graphics.curves()` + `graphics.bars()`.
- **Output**: `artifacts/lifecycle/01-torch-tiny-yolov2/runs/report_curves.png`, `report_bars.png`, `report_result.json`
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/report.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/report.py)

```python
"""Stage 6: Load real training/resumed logs via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "01-torch-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="torch")
    raw_csv = files.load(TRAIN_OUTPUT / "results.csv", verbose=False)

    assert report["history"]["epoch"] == [1, 2], f"Unexpected epochs: {report['history']['epoch']}"
    assert len(raw_csv) == 2
    assert report["best_epoch"] in (1, 2)
    assert "train/loss" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="Torch Tiny YOLOv2 · Selected Record", show=False)
    assert table.row_count >= 1

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=["train/loss", "train/objectness"],
        cols=2,
        best_marker=True,
        show=False,
        save_path=curves_path,
    )
    graphics.bars(
        report,
        metrics=("train/loss",),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "torch",
        "axis": report["config"]["axis"],
        "epochs": report["history"]["epoch"],
        "best_epoch": report["best_epoch"],
        "best_metrics": report["best_metrics"],
        "curves_png": str(curves_path),
        "bars_png": str(bars_path),
    }
    files.save(BASE_ROOT / "runs" / "report_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 7: Short Real-Model Benchmark

- **Purpose**: Execute `detector.benchmark()` on the reloaded checkpoint and a real test image inside the isolated `torch` interpreter.
- **Output**: `artifacts/lifecycle/01-torch-tiny-yolov2/runs/benchmark_result.json`
- **Source**: [`examples/lifecycle/01-torch-tiny-yolov2/benchmark.py`](../../../examples/lifecycle/01-torch-tiny-yolov2/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for TorchTinyYOLOV2Detect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "01-torch-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = models.load("torch/tiny-yolov2-voc", weights=TRAIN_OUTPUT, device=device)

    stats = detector.benchmark(TEST_IMAGE, iterations=3, warmup=1, verbose=False)
    assert isinstance(stats, dict) and stats.get("fps", 0) > 0, f"Invalid benchmark stats: {stats}"

    summary = {
        "model_id": "torch/tiny-yolov2-voc",
        "device": device,
        "interpreter": sys.executable,
        "stats": stats,
    }
    files.save(BASE_ROOT / "runs" / "benchmark_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Known Notes & Verification Status

- **FP32 on CUDA (`amp=False`)**: `TinyYOLOV2` uses `nn.ConstantPad2d((0, 1, 0, 1), -float("inf"))` before its stride-1 `MaxPool2d`, which triggers `NaN`/`Inf` gradients under FP16 `GradScaler`. Run training in FP32 (`amp=False`) on CUDA for deterministic optimizer updates.
- **Inference-only users**: `pycocotools` is included in `[profiles.torch]` for `CocoDetection` training, while `models.load("torch/tiny-yolov2-voc")` continues to work for inference-only `klygo[torch]` installs without requiring `pycocotools`.
- **Verified Status**: **PASS (7/7 stages + env policies + 29/29 unit tests)** on Tesla T4 (`cuda:0`), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

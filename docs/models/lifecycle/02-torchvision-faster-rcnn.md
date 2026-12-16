# Lifecycle Guide 02: `FasterRCNNDetect` (`torchvision`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `FasterRCNNDetect` (`klygo/models/detection/detectors/torchvision_faster_rcnn.py`) |
| Representative Model ID | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` (3 registered variants) |
| All Registered Variants | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn`, `torchvision/faster-rcnn-mobilenet-v3-large-fpn`, `torchvision/faster-rcnn-resnet50-fpn-v2` |
| Environment Profile | `torchvision` (`Python >= 3.11`, `torch>=2.7,<3.0`, `torchvision>=0.22,<1.0`, `pycocotools`) |
| Report Format | `torch` (`results.csv`, `args.yaml`, `train.log`) |
| Weights Source | `DEFAULT` (COCO pretrained) for inference; random initialization (`weights=None, weights_backbone=None`) for smoke training |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, AMP `amp=True`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated virtual environment under `artifacts/lifecycle/02-torchvision-faster-rcnn/` with `uv` (including `pycocotools` for `CocoDetection`). Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/02-torchvision-faster-rcnn/environment.py

# Stages 2-7 (isolated torchvision environment Python)
ENV_PY=artifacts/lifecycle/02-torchvision-faster-rcnn/environments/torchvision/bin/python
$ENV_PY examples/lifecycle/02-torchvision-faster-rcnn/inference.py
$ENV_PY examples/lifecycle/02-torchvision-faster-rcnn/train.py
$ENV_PY examples/lifecycle/02-torchvision-faster-rcnn/resume.py
$ENV_PY examples/lifecycle/02-torchvision-faster-rcnn/reload.py
$ENV_PY examples/lifecycle/02-torchvision-faster-rcnn/report.py
$ENV_PY examples/lifecycle/02-torchvision-faster-rcnn/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Purpose**: Install `[profiles.torchvision]` (`torch`, `torchvision`, `pycocotools`, core `klygo`), verify `env.check()`, and probe `fasterrcnn_mobilenet_v3_large_320_fpn`.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/environment.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'torchvision' environment for FasterRCNNDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "02-torchvision-faster-rcnn"
PROFILE = "torchvision"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import importlib.metadata, json, sys, torch, torchvision, pycocotools, klygo; "
        "from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn; "
        "m = fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None, num_classes=3); "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
        "'pycocotools': importlib.metadata.version('pycocotools'), "
        "'cuda_available': torch.cuda.is_available(), "
        "'params': sum(p.numel() for p in m.parameters()), "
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

## Stage 2: Native & Klygo Inference (All 3 Variants)

- **Purpose**: Compare native `detector.model(tensors)` against Klygo `raw`, `hybrid`, `native`, `managed`, `batch=2`, `stream=True`, and `packed=True`, render native `torchvision.utils.draw_bounding_boxes` + Klygo `plot()`/`save()`, and verify initialization + inference across all 3 registered variants.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/inference.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/inference.py)

```python
"""Stage 2: Native Torchvision and Klygo inference verification for all 3 FasterRCNNDetect variants."""

import json

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.utils import draw_bounding_boxes

from klygo import files, media, models

SLUG = "02-torchvision-faster-rcnn"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
    "torchvision/faster-rcnn-mobilenet-v3-large-fpn",
    "torchvision/faster-rcnn-resnet50-fpn-v2",
)


def _make_sample_image(path):
    files.mkdir(path.parent)
    img = Image.new("RGB", (320, 320), (30, 40, 55))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 50, 150, 170), fill=(220, 50, 50))
    draw.rectangle((170, 140, 280, 260), fill=(50, 200, 70))
    media.save(path, img, overwrite=True, verbose=False)
    return path


def main() -> None:
    files.mkdir(RUN_ROOT)
    sample_a = _make_sample_image(RUN_ROOT / "infer_sample_a.png")
    sample_b = _make_sample_image(RUN_ROOT / "infer_sample_b.png")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Representative variant with pretrained DEFAULT weights
    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    pil_img = media.to_pil(media.load(sample_a)[0])
    native_tensors = detector.input_hook([pil_img], model=detector.model)
    with torch.no_grad():
        native_out = detector.model(native_tensors)

    raw_out = detector.predict(pil_img, mode="raw", verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert len(raw_out) == len(native_out) == 1
    assert torch.allclose(raw_out[0]["boxes"], native_out[0]["boxes"], atol=1e-4)
    assert torch.allclose(raw_out[0]["scores"], native_out[0]["scores"], atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # Native Torchvision visualization via draw_bounding_boxes + Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    img_u8 = torch.from_numpy(np.asarray(pil_img)).permute(2, 0, 1)
    boxes_top = native_out[0]["boxes"][:3].detach().cpu()
    if len(boxes_top) > 0:
        drawn = draw_bounding_boxes(img_u8, boxes_top, width=2)
    else:
        drawn = img_u8
    media.save(native_vis_path, Image.fromarray(drawn.permute(1, 2, 0).numpy()), overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # Verify all remaining variants in FasterRCNNDetect (init + managed inference)
    variants_checked = {rep_id: {"status": "PASS", "num_classes": len(detector.names)}}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, device=device)
        out_v = det_v.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
        assert len(out_v) == 1
        variants_checked[variant_id] = {"status": "PASS", "num_classes": len(det_v.names)}
        del det_v
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result = {
        "model_id": rep_id,
        "device": device,
        "weights_source": "DEFAULT (COCO pretrained)",
        "variants_checked": variants_checked,
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=2", "stream", "packed"],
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

- **Purpose**: Convert the deterministic YOLO smoke dataset to COCO (`datasets.convert`), train a custom 3-class head (background `0` + foreground `1: red_object`, `2: green_object`) with `CocoDetection` and `training.torch.train()`, and verify finite loss and parameter updates.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/train.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/train.py)

```python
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
```

---

## Stage 4: Fresh-Process Resume (Epoch 1 -> 2)

- **Purpose**: Resume from `weights/last.pth` in a fresh process, verifying epoch `1 -> 2`, `global_step` progression, optimizer and scheduler state, and preserved history.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/resume.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/resume.py)

```python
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
```

---

## Stage 5: Checkpoint & Run-Directory Reload

- **Purpose**: Reload from run directory, `weights/best.pth`, and `weights/last.pth` in a fresh process, verify custom head size (`out_features=3`) and auto-restored foreground names `{1: "red_object", 2: "green_object"}`, check exact parity with native Torchvision reload, and confirm missing weights raise an explicit error.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/reload.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and checkpoints."""

import json

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.utils import draw_bounding_boxes

from klygo import files, media, models

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_ckpt = TRAIN_OUTPUT / "weights" / "best.pth"
    last_ckpt = TRAIN_OUTPUT / "weights" / "last.pth"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_ckpt, device=device)
    det_last = models.load(MODEL_ID, weights=last_ckpt, device=device)

    expected_names = {1: "red_object", 2: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pth: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.pth: {det_last.names}"
    assert det_dir.model.roi_heads.box_predictor.cls_score.out_features == 3

    # Native Torchvision reload parity check
    raw_ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    native_model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=3,
        **raw_ckpt["model_config"],
    )
    native_model.load_state_dict(raw_ckpt["state_dict"])
    native_model.to(device).eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    tensors = det_dir.input_hook([pil_img], model=det_dir.model)
    with torch.no_grad():
        native_out = native_model(tensors)
    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", verbose=False)
    klygo_raw_best = det_best.predict(pil_img, mode="raw", verbose=False)
    assert torch.allclose(klygo_raw_dir[0]["boxes"], native_out[0]["boxes"], atol=1e-4)
    assert torch.allclose(klygo_raw_best[0]["boxes"], native_out[0]["boxes"], atol=1e-4)

    # Managed inference & visualization
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    img_u8 = torch.from_numpy(np.asarray(pil_img)).permute(2, 0, 1)
    boxes_top = native_out[0]["boxes"][:2].detach().cpu()
    drawn = draw_bounding_boxes(img_u8, boxes_top, width=2) if len(boxes_top) > 0 else img_u8
    media.save(native_vis, Image.fromarray(drawn.permute(1, 2, 0).numpy()), overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    # Negative check: missing checkpoint must raise (never fall back to DEFAULT pretrained)
    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pth", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None, "Expected error when loading missing weights path"

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "head_out_features": det_dir.model.roi_heads.box_predictor.cls_score.out_features,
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

- **Purpose**: Load `results.csv` via `reports.load(..., format="torch")`, build a Rich summary table via `utils.tabulate()`, and render `graphics.curves()` + `graphics.bars()`.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/report.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/report.py)

```python
"""Stage 6: Load real training/resumed logs via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="torch")
    raw_csv = files.load(TRAIN_OUTPUT / "results.csv", verbose=False)

    assert report["history"]["epoch"] == [1, 2], f"Unexpected epochs: {report['history']['epoch']}"
    assert len(raw_csv) == 2
    assert report["best_epoch"] in (1, 2)
    assert "train/loss" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="Faster R-CNN · Selected Record", show=False)
    assert table.row_count >= 1

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=["train/loss", "train/loss_classifier"],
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

- **Purpose**: Run `detector.benchmark()` on the reloaded Faster R-CNN checkpoint inside the isolated `torchvision` interpreter.
- **Source**: [`examples/lifecycle/02-torchvision-faster-rcnn/benchmark.py`](../../../examples/lifecycle/02-torchvision-faster-rcnn/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for FasterRCNNDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)

    stats = detector.benchmark(TEST_IMAGE, iterations=3, warmup=1, verbose=False)
    assert isinstance(stats, dict) and stats.get("fps", 0) > 0, f"Invalid benchmark stats: {stats}"

    summary = {
        "model_id": MODEL_ID,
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

## Verification Status

- **Verified Status**: **PASS (10/10 cases, 3/3 variants)** on Tesla T4 (`cuda:0`, `amp=True`), `fps=51.3`, `latency_avg_ms=19.49`, recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

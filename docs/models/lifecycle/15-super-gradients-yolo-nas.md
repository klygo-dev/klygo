# Lifecycle Guide 15: `SuperGradientsYOLONASDetect` (`super-gradients`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `SuperGradientsYOLONASDetect` (`klygo/models/detection/detectors/super_gradients_yolo_nas.py`) |
| Representative Model ID | `super-gradients/yolo-nas-s` (3 registered variants) |
| All Registered Variants | `super-gradients/yolo-nas-s`, `super-gradients/yolo-nas-m`, `super-gradients/yolo-nas-l` |
| Environment Profile | `super-gradients` (`Python >= 3.10`, `super-gradients==3.6.1`, `setuptools<80`) |
| Report Format | `super_gradients` (TensorBoard `events.out.tfevents.*`) |
| Weights Source | Random initialization (`pretrained_weights=None`; upstream `sghub.deci.ai` decommissioned) |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `super-gradients` environment under `artifacts/lifecycle/15-super-gradients-yolo-nas/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/15-super-gradients-yolo-nas/environment.py

# Stages 2-7 (isolated super-gradients environment Python)
ENV_PY=artifacts/lifecycle/15-super-gradients-yolo-nas/environments/super-gradients/bin/python
$ENV_PY examples/lifecycle/15-super-gradients-yolo-nas/inference.py
$ENV_PY examples/lifecycle/15-super-gradients-yolo-nas/train.py
$ENV_PY examples/lifecycle/15-super-gradients-yolo-nas/resume.py
$ENV_PY examples/lifecycle/15-super-gradients-yolo-nas/reload.py
$ENV_PY examples/lifecycle/15-super-gradients-yolo-nas/report.py
$ENV_PY examples/lifecycle/15-super-gradients-yolo-nas/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/environment.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'super-gradients' environment for SuperGradientsYOLONASDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "15-super-gradients-yolo-nas"
PROFILE = "super-gradients"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, sys, torch, super_gradients, klygo; "
        "sys.__stdout__.write(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'super_gradients': super_gradients.__version__, "
        "'torch': torch.__version__, "
        "'cuda_available': torch.cuda.is_available(), "
        "'klygo_file': klygo.__file__"
        "}) + '\\n'); sys.__stdout__.flush()"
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

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/inference.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/inference.py)

```python
"""Stage 2: Native SuperGradients YOLO-NAS and Klygo inference verification for all 3 variants."""

import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "15-super-gradients-yolo-nas"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "super-gradients/yolo-nas-s",
    "super-gradients/yolo-nas-m",
    "super-gradients/yolo-nas-l",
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

    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, pretrained_weights=None, device=device)
    detector.warmup()

    # 1. Native SuperGradients predict vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_out = detector.model.predict([pil_img], conf=0.05)
    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    n_pred = (native_out if hasattr(native_out, "prediction") else native_out[0]).prediction
    r_pred = (raw_out if hasattr(raw_out, "prediction") else raw_out[0]).prediction
    assert np.allclose(r_pred.bboxes_xyxy, n_pred.bboxes_xyxy, atol=1e-4)
    assert np.allclose(r_pred.confidence, n_pred.confidence, atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert native_mode_out is not None
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_pred.bboxes_xyxy[:3]:
        draw.rectangle(box.tolist(), outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify remaining 2 registered variants
    variants_checked = {rep_id: "PASS"}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, pretrained_weights=None, device=device)
        out_v = det_v.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
        assert len(out_v) == 1
        variants_checked[variant_id] = "PASS"
        del det_v
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result = {
        "model_id": rep_id,
        "device": device,
        "variants_passed": len(variants_checked),
        "variants_total": len(ALL_VARIANTS),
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

## Stage 3: Native SuperGradients Training (Epoch 1)

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/train.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/train.py)

```python
"""Stage 3: Native SuperGradients Trainer YOLO-NAS S training (epoch 1) on synthetic YOLO dataset."""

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

from examples.training.make_smoke_dataset import make_dataset
from klygo import files

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
CKPT_ROOT = BASE_ROOT / "runs" / "sg"


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(CKPT_ROOT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    labels = files.load(YOLO_DATASET / "data.yaml", verbose=False)["names"]
    classes = (
        labels
        if isinstance(labels, list)
        else [labels[key] for key in sorted(labels, key=int)]
    )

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

    files.mkdir(CKPT_ROOT)
    trainer = Trainer(experiment_name="yolo-nas", ckpt_root_dir=str(CKPT_ROOT.resolve()))
    training_params = dict(
        max_epochs=1,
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

    run_dir = files.path(trainer.checkpoints_dir_path)
    assert files.is_file(run_dir / "ckpt_latest.pth"), f"Missing ckpt_latest.pth in {run_dir}"
    assert files.is_file(run_dir / "ckpt_best.pth"), f"Missing ckpt_best.pth in {run_dir}"

    summary = {
        "device": "cuda:0" if use_cuda else "cpu",
        "classes": classes,
        "epoch": 1,
        "run_dir": str(run_dir.resolve()),
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/resume.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/resume.py)

```python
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
```

---

## Stage 5: Checkpoint Reload

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/reload.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and ckpt_best.pth."""

import json

import numpy as np
from PIL import ImageDraw
from super_gradients.training import models as sg_models
import torch

from klygo import files, media, models

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "super-gradients/yolo-nas-s"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resume_info = files.load(BASE_ROOT / "runs" / "resume_result.json", verbose=False)
    run_dir = files.path(resume_info["run_dir"])
    best_path = files.path(resume_info["checkpoint"])
    assert files.is_file(best_path)

    det_dir = models.load(MODEL_ID, weights=run_dir, device=device)
    det_best = models.load(MODEL_ID, weights=best_path, num_classes=2, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from {best_path.name}: {det_best.names}"

    # Native SuperGradients reload parity check
    native_model = sg_models.get("yolo_nas_s", num_classes=2, checkpoint_path=str(best_path)).to(device).eval()
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_out = native_model.predict([pil_img], conf=0.05)
    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_best = det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False)

    n_pred = (native_out if hasattr(native_out, "prediction") else native_out[0]).prediction
    d_pred = (klygo_raw_dir if hasattr(klygo_raw_dir, "prediction") else klygo_raw_dir[0]).prediction
    b_pred = (klygo_raw_best if hasattr(klygo_raw_best, "prediction") else klygo_raw_best[0]).prediction
    assert np.allclose(d_pred.bboxes_xyxy, n_pred.bboxes_xyxy, atol=1e-4)
    assert np.allclose(b_pred.bboxes_xyxy, n_pred.bboxes_xyxy, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_pred.bboxes_xyxy[:2]:
        draw.rectangle(box.tolist(), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pth", num_classes=2, device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", best_path.name],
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

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/report.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/report.py)

```python
"""Stage 6: Load real SuperGradients TensorBoard events via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    resume_info = files.load(BASE_ROOT / "runs" / "resume_result.json", verbose=False)
    run_dir = files.path(resume_info["run_dir"])
    report = reports.load(run_dir, format="super_gradients")
    assert report["best_metrics"], "Expected non-empty best_metrics from SuperGradients events"

    table = utils.tabulate(report["best_metrics"], title="SuperGradients YOLO-NAS S · Selected Record", show=False)
    assert table.row_count >= 1

    numeric_keys = [
        k for k, v in report["best_metrics"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    plot_metrics = [k for k in ("mAP50-95", "mAP50", "train/loss", "val/loss") if k in report["history"]]
    if not plot_metrics:
        plot_metrics = numeric_keys[:2]

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=plot_metrics[:2],
        cols=min(2, len(plot_metrics[:2])),
        best_marker=True,
        show=False,
        save_path=curves_path,
    )
    graphics.bars(
        report,
        metrics=tuple(plot_metrics[:2]),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "super_gradients",
        "axis": report["config"]["axis"],
        "best_step": report["config"].get("best_step"),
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

- **Source**: [`examples/lifecycle/15-super-gradients-yolo-nas/benchmark.py`](../../../examples/lifecycle/15-super-gradients-yolo-nas/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for SuperGradientsYOLONASDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "super-gradients/yolo-nas-s"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resume_info = files.load(BASE_ROOT / "runs" / "resume_result.json", verbose=False)
    run_dir = files.path(resume_info["run_dir"])
    detector = models.load(MODEL_ID, weights=run_dir, device=device)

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

- **Verified Status**: **PASS (10/10 cases, 3/3 variants)** on Tesla T4 (`cuda:0`), resume `epoch 1 -> 2`, `train/loss=4.2853`, `val/loss=4.3669`, `fps=6.0`, `latency_avg_ms=167.34`, `PKGS_UNCHANGED=True` (168 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

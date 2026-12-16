# Lifecycle Guide 13: `MMDetRTMDetDetect` (`mmdet`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `MMDetRTMDetDetect` (`klygo/models/detection/detectors/mmdet_rtmdet.py`) |
| Representative Model ID | `mmdet/rtmdet-tiny` (5 registered variants) |
| All Registered Variants | `mmdet/rtmdet-tiny`, `mmdet/rtmdet-s`, `mmdet/rtmdet-m`, `mmdet/rtmdet-l`, `mmdet/rtmdet-x` |
| Environment Profile | `mmdet` (`Python >= 3.11`, `numpy<2`, `torch==2.1.2`, `torchvision==0.16.2`, `mmengine`, `mmcv==2.1.0`, `mmdet`) |
| Report Format | `mmdet` (`vis_data/scalars.json`) |
| Weights Source | OpenMMLab MMDetection model zoo COCO pretrained checkpoints |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `mmdet` environment under `artifacts/lifecycle/13-mmdet-rtmdet/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/13-mmdet-rtmdet/environment.py

# Stages 2-7 (isolated mmdet environment Python)
ENV_PY=artifacts/lifecycle/13-mmdet-rtmdet/environments/mmdet/bin/python
$ENV_PY examples/lifecycle/13-mmdet-rtmdet/inference.py
$ENV_PY examples/lifecycle/13-mmdet-rtmdet/train.py
$ENV_PY examples/lifecycle/13-mmdet-rtmdet/resume.py
$ENV_PY examples/lifecycle/13-mmdet-rtmdet/reload.py
$ENV_PY examples/lifecycle/13-mmdet-rtmdet/report.py
$ENV_PY examples/lifecycle/13-mmdet-rtmdet/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/environment.py`](../../../examples/lifecycle/13-mmdet-rtmdet/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'mmdet' environment for MMDetRTMDetDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "13-mmdet-rtmdet"
PROFILE = "mmdet"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, sys, torch, torchvision, mmengine, mmcv, mmdet, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'mmdet': mmdet.__version__, "
        "'mmcv': mmcv.__version__, "
        "'mmengine': mmengine.__version__, "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
        "'cuda_available': torch.cuda.is_available(), "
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

## Stage 2: Native & Klygo Inference (All 5 Variants)

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/inference.py`](../../../examples/lifecycle/13-mmdet-rtmdet/inference.py)

```python
"""Stage 2: Native MMDetection RTMDet and Klygo inference verification for all 5 variants."""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "13-mmdet-rtmdet"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "mmdet/rtmdet-tiny",
    "mmdet/rtmdet-s",
    "mmdet/rtmdet-m",
    "mmdet/rtmdet-l",
    "mmdet/rtmdet-x",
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
    detector = models.load(rep_id, device=device)
    detector.warmup()

    # 1. Native MMDetection test_step vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img])
    with torch.no_grad():
        native_out = detector.model.test_step(native_inputs)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    n_inst = native_out[0].pred_instances.cpu()
    r_inst = raw_out[0].pred_instances.cpu()
    assert torch.allclose(r_inst.bboxes, n_inst.bboxes, atol=1e-4)
    assert torch.allclose(r_inst.scores, n_inst.scores, atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1 and len(native_mode_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_inst.bboxes[:3].tolist():
        draw.rectangle(box, outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify remaining 4 registered variants
    variants_checked = {rep_id: "PASS"}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, device=device)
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

## Stage 3: Native MMDetection Training (Epoch 1)

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/train.py`](../../../examples/lifecycle/13-mmdet-rtmdet/train.py)

```python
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
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/resume.py`](../../../examples/lifecycle/13-mmdet-rtmdet/resume.py)

```python
"""Stage 4: Fresh-process MMDetection MMEngine Runner resume (epoch 1 -> 2)."""

import json

from mmdet.utils import register_all_modules
from mmengine.config import Config
from mmengine.runner import Runner
import torch

from klygo import files

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    register_all_modules()
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    cfg = Config.fromfile(str(TRAIN_OUTPUT / "training_config.py"))
    cfg.work_dir = str(TRAIN_OUTPUT.resolve())
    cfg.train_cfg.max_epochs = 2
    cfg.resume = True
    cfg.dump(str(TRAIN_OUTPUT / "training_config.py"))

    Runner.from_cfg(cfg).train()

    assert files.is_file(TRAIN_OUTPUT / "epoch_2.pth")
    summary = {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "epoch_before_resume": 1,
        "epoch_after_resume": 2,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint Reload

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/reload.py`](../../../examples/lifecycle/13-mmdet-rtmdet/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and epoch_2.pth."""

import json

from mmdet.apis import DetInferencer
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "mmdet/rtmdet-tiny"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg_path = TRAIN_OUTPUT / "training_config.py"
    epoch_ckpt = TRAIN_OUTPUT / "epoch_2.pth"
    assert files.is_file(cfg_path) and files.is_file(epoch_ckpt)

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_epoch = models.load(MODEL_ID, weights=epoch_ckpt, model_config=cfg_path, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_epoch.names == expected_names, f"Unexpected names from epoch_2.pth: {det_epoch.names}"

    # Native MMDetection reload parity check
    native_inf = DetInferencer(
        model=str(cfg_path),
        weights=str(epoch_ckpt),
        device=device,
        show_progress=False,
    )
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_epoch.input_hook([pil_img])
    with torch.no_grad():
        native_out = native_inf.model.test_step(native_inputs)

    klygo_raw_epoch = det_epoch.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    n_inst = native_out[0].pred_instances.cpu()
    r_inst = klygo_raw_epoch[0].pred_instances.cpu()
    assert torch.allclose(r_inst.bboxes, n_inst.bboxes, atol=1e-4)
    assert torch.allclose(r_inst.scores, n_inst.scores, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_inst.bboxes[:2].tolist():
        draw.rectangle(box, outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pth", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "epoch_2.pth"],
        "epoch_matches_native": True,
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

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/report.py`](../../../examples/lifecycle/13-mmdet-rtmdet/report.py)

```python
"""Stage 6: Load real MMDetection scalars.json via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="mmdet")
    assert report["best_metrics"], "Expected non-empty best_metrics from MMDet scalars.json"

    table = utils.tabulate(report["best_metrics"], title="MMDet RTMDet Tiny · Selected Record", show=False)
    assert table.row_count >= 1

    numeric_keys = [
        k for k, v in report["best_metrics"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    plot_metrics = [k for k in ("mAP50-95", "mAP50", "train/loss", "loss") if k in report["history"]]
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
        "format": "mmdet",
        "axis": report["config"]["axis"],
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

- **Source**: [`examples/lifecycle/13-mmdet-rtmdet/benchmark.py`](../../../examples/lifecycle/13-mmdet-rtmdet/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for MMDetRTMDetDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "mmdet/rtmdet-tiny"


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

- **Verified Status**: **PASS (10/10 cases, 5/5 variants)** on Tesla T4 (`cuda:0`), resume `epoch 1 -> 2`, `train/loss=0.0088`, `fps=25.8`, `latency_avg_ms=38.75`, `PKGS_UNCHANGED=True` (67 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

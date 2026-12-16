# Lifecycle Guide 14: `PaddlePPYOLOEDetect` (`paddle`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `PaddlePPYOLOEDetect` (`klygo/models/detection/detectors/paddle_ppyoloe.py`) |
| Representative Model ID | `paddledetection/ppyoloe-plus-s-coco` (4 registered variants) |
| All Registered Variants | `paddledetection/ppyoloe-plus-s-coco`, `paddledetection/ppyoloe-plus-m-coco`, `paddledetection/ppyoloe-plus-l-coco`, `paddledetection/ppyoloe-plus-x-coco` |
| Environment Profile | `paddle` (`Python >= 3.11`, `paddlepaddle`, `PaddleDetection@release/2.8`, `visualdl`, `pycocotools`) |
| Report Format | `paddledet` (VisualDL `vdlrecords.*`) |
| Weights Source | PaddleDetection official model zoo COCO pretrained weights |
| Verified Device | Colab Linux `6.6.159+` (`paddlepaddle` CPU wheel) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `paddle` environment under `artifacts/lifecycle/14-paddle-ppyoloe/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/14-paddle-ppyoloe/environment.py

# Stages 2-7 (isolated paddle environment Python)
ENV_PY=artifacts/lifecycle/14-paddle-ppyoloe/environments/paddle/bin/python
$ENV_PY examples/lifecycle/14-paddle-ppyoloe/inference.py
$ENV_PY examples/lifecycle/14-paddle-ppyoloe/train.py
$ENV_PY examples/lifecycle/14-paddle-ppyoloe/resume.py
$ENV_PY examples/lifecycle/14-paddle-ppyoloe/reload.py
$ENV_PY examples/lifecycle/14-paddle-ppyoloe/report.py
$ENV_PY examples/lifecycle/14-paddle-ppyoloe/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/environment.py`](../../../examples/lifecycle/14-paddle-ppyoloe/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'paddle' environment for PaddlePPYOLOEDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "14-paddle-ppyoloe"
PROFILE = "paddle"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, sys, paddle, ppdet, visualdl, klygo; "
        "import ppdet.utils.download as d; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'paddle': paddle.__version__, "
        "'cuda_compiled': paddle.is_compiled_with_cuda(), "
        "'configs_home': str(d.CONFIGS_HOME), "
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

## Stage 2: Native & Klygo Inference (All 4 Variants)

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/inference.py`](../../../examples/lifecycle/14-paddle-ppyoloe/inference.py)

```python
"""Stage 2: Native PaddleDetection PP-YOLOE+ and Klygo inference verification for all 4 variants."""

import json

import numpy as np
import paddle
from PIL import Image, ImageDraw

from klygo import files, media, models

SLUG = "14-paddle-ppyoloe"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "paddledetection/ppyoloe-plus-s-coco",
    "paddledetection/ppyoloe-plus-m-coco",
    "paddledetection/ppyoloe-plus-l-coco",
    "paddledetection/ppyoloe-plus-x-coco",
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
    device = "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"

    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    # 1. Native PaddleDetection forward vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img], model=detector.model)
    with paddle.no_grad():
        native_out = detector.model(native_inputs)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert np.allclose(raw_out["bbox"].numpy(), native_out["bbox"].numpy(), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert isinstance(native_mode_out, dict) and "bbox" in native_mode_out
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for row in native_out["bbox"].numpy()[:3]:
        if len(row) >= 6 and row[1] > 0.05:
            draw.rectangle(row[2:6].tolist(), outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify remaining 3 registered variants
    variants_checked = {rep_id: "PASS"}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, device=device)
        out_v = det_v.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
        assert len(out_v) == 1
        variants_checked[variant_id] = "PASS"
        del det_v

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

## Stage 3: Native PaddleDetection Training (Epoch 1)

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/train.py`](../../../examples/lifecycle/14-paddle-ppyoloe/train.py)

```python
"""Stage 3: Native PaddleDetection Trainer training (epoch 1) with VisualDL logging."""

import json

import paddle
from ppdet.core.workspace import load_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config, check_gpu, check_version
import ppdet.utils.download as ppdet_download

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
COCO_DATASET = BASE_ROOT / "dataset_coco"
RUN_PARENT = BASE_ROOT / "runs"
TRAIN_OUTPUT = RUN_PARENT / "custom_ppyoloe"


def main() -> None:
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
    categories = annotations["categories"]
    names = {index: category["name"] for index, category in enumerate(categories)}

    files.mkdir(TRAIN_OUTPUT)
    files.copy(files.path(ppdet_download.CONFIGS_HOME), TRAIN_OUTPUT / "configs")
    custom_cfg = TRAIN_OUTPUT / "configs" / "klygo" / "custom_ppyoloe.yml"
    files.mkdir(custom_cfg.parent)

    use_gpu = paddle.is_compiled_with_cuda()
    device = "gpu:0" if use_gpu else "cpu"
    paddle.set_device(device)

    config = {
        "_BASE_": ["../ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml"],
        "num_classes": len(names),
        "epoch": 1,
        "snapshot_epoch": 1,
        "save_dir": str(TRAIN_OUTPUT.resolve()),
        "use_gpu": use_gpu,
        "worker_num": 0,
        "log_iter": 1,
        "TrainReader": {"batch_size": 2, "worker_num": 0},
        "EvalReader": {"batch_size": 1, "worker_num": 0},
        "TrainDataset": {
            "name": "COCODataSet",
            "dataset_dir": str(COCO_DATASET.resolve()),
            "image_dir": "images",
            "anno_path": "annotations/instances_train.json",
            "data_fields": ["image", "gt_bbox", "gt_class", "is_crowd"],
            "allow_empty": True,
        },
        "EvalDataset": {
            "name": "COCODataSet",
            "dataset_dir": str(COCO_DATASET.resolve()),
            "image_dir": "images",
            "anno_path": "annotations/instances_val.json",
            "allow_empty": True,
        },
        "TestDataset": {
            "name": "ImageFolder",
            "dataset_dir": str(COCO_DATASET.resolve()),
            "anno_path": "annotations/instances_val.json",
        },
    }
    files.save(custom_cfg, config, overwrite=True, verbose=False)
    files.save(
        TRAIN_OUTPUT / "klygo-checkpoint.json",
        {"names": names, "model_config": "configs/klygo/custom_ppyoloe.yml"},
        overwrite=True,
        verbose=False,
    )

    cfg = load_config(str(custom_cfg))
    cfg.use_gpu = use_gpu
    cfg.use_vdl = True
    cfg.vdl_log_dir = str((TRAIN_OUTPUT / "vdl").resolve())
    check_config(cfg)
    check_gpu(cfg.use_gpu)
    check_version()

    trainer = Trainer(cfg, mode="train")
    if cfg.get("pretrain_weights"):
        trainer.load_weights(cfg.pretrain_weights)
    trainer.train(validate=True)

    pdparams = sorted(p.name for p in files.find(TRAIN_OUTPUT, "*.pdparams"))
    vdl_files = sorted(files.find(TRAIN_OUTPUT / "vdl", "vdlrecords*", recursive=True))
    assert pdparams, f"Expected .pdparams checkpoint in {TRAIN_OUTPUT}"
    assert vdl_files, f"Expected VisualDL log in {TRAIN_OUTPUT / 'vdl'}"

    summary = {
        "device": device,
        "names": names,
        "epoch": 1,
        "pdparams": pdparams,
        "vdl_count": len(vdl_files),
    }
    files.save(RUN_PARENT / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/resume.py`](../../../examples/lifecycle/14-paddle-ppyoloe/resume.py)

```python
"""Stage 4: Fresh-process PaddleDetection Trainer resume (epoch 1 -> 2)."""

import json

import paddle
from ppdet.core.workspace import load_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config, check_gpu, check_version

from klygo import files

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
RUN_PARENT = BASE_ROOT / "runs"
TRAIN_OUTPUT = RUN_PARENT / "custom_ppyoloe"


def main() -> None:
    custom_cfg = TRAIN_OUTPUT / "configs" / "klygo" / "custom_ppyoloe.yml"
    assert files.is_file(custom_cfg)

    raw_cfg = files.load(custom_cfg, verbose=False)
    raw_cfg["epoch"] = 2
    files.save(custom_cfg, raw_cfg, overwrite=True, verbose=False)

    resume_candidates = (TRAIN_OUTPUT / "0.pdparams", TRAIN_OUTPUT / "model_final.pdparams")
    resume_file = next((p for p in resume_candidates if files.is_file(p)), None)
    assert resume_file is not None, f"Missing resume checkpoint in {TRAIN_OUTPUT}"
    resume_prefix = str(resume_file.with_suffix("").resolve())

    use_gpu = paddle.is_compiled_with_cuda()
    device = "gpu:0" if use_gpu else "cpu"
    paddle.set_device(device)

    cfg = load_config(str(custom_cfg))
    cfg.use_gpu = use_gpu
    cfg.use_vdl = True
    cfg.vdl_log_dir = str((TRAIN_OUTPUT / "vdl").resolve())
    check_config(cfg)
    check_gpu(cfg.use_gpu)
    check_version()

    trainer = Trainer(cfg, mode="train")
    trainer.resume_weights(resume_prefix)
    trainer.train(validate=True)

    pdparams = sorted(p.name for p in files.find(TRAIN_OUTPUT, "*.pdparams"))
    summary = {
        "device": device,
        "resumed_from": resume_file.name,
        "epoch_after_resume": 2,
        "pdparams": pdparams,
    }
    files.save(RUN_PARENT / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint Reload

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/reload.py`](../../../examples/lifecycle/14-paddle-ppyoloe/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and best_model/model_final."""

import json

import numpy as np
import paddle
from PIL import ImageDraw
from ppdet.core.workspace import create, load_config
from ppdet.utils.checkpoint import load_weight

from klygo import files, media, models

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "custom_ppyoloe"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "paddledetection/ppyoloe-plus-s-coco"


def main() -> None:
    device = "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"
    cfg_path = TRAIN_OUTPUT / "configs" / "klygo" / "custom_ppyoloe.yml"
    best_candidates = (TRAIN_OUTPUT / "best_model.pdparams", TRAIN_OUTPUT / "model_final.pdparams")
    best_path = next((p for p in best_candidates if files.is_file(p)), None)
    assert best_path is not None

    expected_names = {0: "red_object", 1: "green_object"}
    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(
        MODEL_ID,
        weights=best_path,
        model_config=str(cfg_path),
        class_names=expected_names,
        device=device,
    )

    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pdparams: {det_best.names}"

    # Native PaddleDetection reload parity check
    paddle.set_device(device)
    cfg = load_config(str(cfg_path))
    native_model = create(cfg["architecture"])
    load_weight(native_model, str(best_path))
    native_model.eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_best.input_hook([pil_img], model=native_model)
    with paddle.no_grad():
        native_out = native_model(native_inputs)

    klygo_raw_best = det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    assert np.allclose(klygo_raw_best["bbox"].numpy(), native_out["bbox"].numpy(), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for row in native_out["bbox"].numpy()[:2]:
        if len(row) >= 6 and row[1] > 0.05:
            draw.rectangle(row[2:6].tolist(), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pdparams", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", best_path.name],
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

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/report.py`](../../../examples/lifecycle/14-paddle-ppyoloe/report.py)

```python
"""Stage 6: Load real PaddleDetection VisualDL logs via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "custom_ppyoloe"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="paddledet")
    assert report["best_metrics"], "Expected non-empty best_metrics from PaddleDetection VisualDL logs"

    table = utils.tabulate(report["best_metrics"], title="PaddleDetection PP-YOLOE+ · Selected Record", show=False)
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
        "format": "paddledet",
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

- **Source**: [`examples/lifecycle/14-paddle-ppyoloe/benchmark.py`](../../../examples/lifecycle/14-paddle-ppyoloe/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for PaddlePPYOLOEDetect."""

import json
import sys

import paddle

from klygo import files, models

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "custom_ppyoloe"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "paddledetection/ppyoloe-plus-s-coco"


def main() -> None:
    device = "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"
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

- **Verified Status**: **PASS (10/10 cases, 4/4 variants)** on Colab Linux (`paddlepaddle` CPU wheel), resume `epoch 1 -> 2`, `train/loss=5.1083`, `mAP50-95=0.0014`, `fps=1.2`, `latency_avg_ms=810.69`, `PKGS_UNCHANGED=True` (82 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

# Lifecycle Guide 11: `RFDETRDetect` (`rfdetr`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `RFDETRDetect` (`klygo/models/detection/detectors/roboflow_rf_detr.py`) |
| Representative Model ID | `rfdetr/nano` (5 registered variants) |
| All Registered Variants | `rfdetr/nano`, `rfdetr/small`, `rfdetr/medium`, `rfdetr/large`, `rfdetr/base` |
| Environment Profile | `rfdetr` (`Python >= 3.11`, `rfdetr[train,loggers]`) |
| Report Format | `rfdetr` (`metrics.csv`) |
| Weights Source | Roboflow RF-DETR pretrained COCO checkpoints |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `rfdetr` environment under `artifacts/lifecycle/11-rfdetr/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/11-rfdetr/environment.py

# Stages 2-7 (isolated rfdetr environment Python)
ENV_PY=artifacts/lifecycle/11-rfdetr/environments/rfdetr/bin/python
$ENV_PY examples/lifecycle/11-rfdetr/inference.py
$ENV_PY examples/lifecycle/11-rfdetr/train.py
$ENV_PY examples/lifecycle/11-rfdetr/resume.py
$ENV_PY examples/lifecycle/11-rfdetr/reload.py
$ENV_PY examples/lifecycle/11-rfdetr/report.py
$ENV_PY examples/lifecycle/11-rfdetr/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/11-rfdetr/environment.py`](../../../examples/lifecycle/11-rfdetr/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'rfdetr' environment for RFDETRDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "11-rfdetr"
PROFILE = "rfdetr"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import importlib.metadata, json, sys, torch, rfdetr, supervision, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'rfdetr': importlib.metadata.version('rfdetr'), "
        "'supervision': supervision.__version__, "
        "'torch': torch.__version__, "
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

- **Source**: [`examples/lifecycle/11-rfdetr/inference.py`](../../../examples/lifecycle/11-rfdetr/inference.py)

```python
"""Stage 2: Native RF-DETR and Klygo inference verification for all 5 variants."""

import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "11-rfdetr"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "rfdetr/nano",
    "rfdetr/small",
    "rfdetr/medium",
    "rfdetr/large",
    "rfdetr/base",
)


def _make_sample_image(path):
    files.mkdir(path.parent)
    img = Image.new("RGB", (320, 320), (30, 40, 55))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 50, 150, 170), fill=(220, 50, 50))
    draw.rectangle((170, 140, 280, 260), fill=(50, 200, 70))
    media.save(path, img, overwrite=True, verbose=False)
    return path


def _unwrap_sv(out):
    return out[0] if isinstance(out, (list, tuple)) else out


def main() -> None:
    files.mkdir(RUN_ROOT)
    sample_a = _make_sample_image(RUN_ROOT / "infer_sample_a.png")
    sample_b = _make_sample_image(RUN_ROOT / "infer_sample_b.png")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    # 1. Native RF-DETR predict vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_out = _unwrap_sv(detector.model.predict([pil_img], threshold=0.05))
    raw_out = _unwrap_sv(detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False))
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert np.allclose(raw_out.xyxy, native_out.xyxy, atol=1e-4)
    if len(native_out) > 0:
        assert np.allclose(raw_out.confidence, native_out.confidence, atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert native_mode_out is not None
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in native_out.xyxy[:3]:
        draw.rectangle(box.tolist(), outline=(255, 215, 0), width=2)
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

## Stage 3: Native RF-DETR Training (Epoch 1)

- **Source**: [`examples/lifecycle/11-rfdetr/train.py`](../../../examples/lifecycle/11-rfdetr/train.py)

```python
"""Stage 3: Native RF-DETR Nano training (epoch 1) on synthetic YOLO dataset."""

import json

from rfdetr import RFDETRNano
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import files

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    data_yaml = YOLO_DATASET / "data.yaml"
    settings = files.load(data_yaml, verbose=False)
    settings["path"] = str(YOLO_DATASET.resolve())
    files.save(data_yaml, settings, overwrite=True, verbose=False)

    raw_names = settings["names"]
    names = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
    names = {int(cid): label for cid, label in names.items()}

    files.mkdir(TRAIN_OUTPUT)
    architecture = {"num_classes": len(names), "resolution": 384}
    files.save(
        TRAIN_OUTPUT / "klygo-checkpoint.json",
        {"names": names, "model_config": architecture},
        overwrite=True,
        verbose=False,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = RFDETRNano(**architecture, device=device)
    model.train(
        dataset_file="yolo",
        dataset_dir=str(YOLO_DATASET.resolve()),
        output_dir=str(TRAIN_OUTPUT.resolve()),
        epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
        checkpoint_interval=1,
    )

    entries = sorted(p.name for p in files.list_entries(TRAIN_OUTPUT))
    has_ckpt = any(name in entries for name in ("last.ckpt", "checkpoint.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth"))
    assert has_ckpt, f"Expected RF-DETR checkpoint in {TRAIN_OUTPUT}, found {entries}"

    summary = {
        "device": device,
        "architecture": architecture,
        "entries": entries,
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/11-rfdetr/resume.py`](../../../examples/lifecycle/11-rfdetr/resume.py)

```python
"""Stage 4: Fresh-process RF-DETR Nano resume (epoch 1 -> 2)."""

import json

from rfdetr import RFDETRNano
import torch

from klygo import files

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    meta = files.load(TRAIN_OUTPUT / "klygo-checkpoint.json", verbose=False)
    architecture = meta["model_config"]

    resume_candidates = [
        TRAIN_OUTPUT / "last.ckpt",
        TRAIN_OUTPUT / "checkpoint.pth",
        *sorted(files.find(TRAIN_OUTPUT, "*.ckpt", recursive=True)),
        TRAIN_OUTPUT / "checkpoint_best_total.pth",
        TRAIN_OUTPUT / "checkpoint_best_regular.pth",
        TRAIN_OUTPUT / "checkpoint_best_ema.pth",
        *sorted(files.find(TRAIN_OUTPUT, "*.pth", recursive=True)),
    ]
    resume_path = next((p for p in resume_candidates if files.is_file(p)), None)
    assert resume_path is not None, f"Missing resume checkpoint in {TRAIN_OUTPUT}: {sorted(p.name for p in files.list_entries(TRAIN_OUTPUT))}"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = RFDETRNano(**architecture, device=device)
    model.train(
        dataset_file="yolo",
        dataset_dir=str(YOLO_DATASET.resolve()),
        output_dir=str(TRAIN_OUTPUT.resolve()),
        epochs=2,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
        checkpoint_interval=1,
        resume=str(resume_path.resolve()),
    )

    entries = sorted(p.name for p in files.list_entries(TRAIN_OUTPUT))
    summary = {
        "device": device,
        "resumed_from": resume_path.name,
        "entries": entries,
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint Reload

- **Source**: [`examples/lifecycle/11-rfdetr/reload.py`](../../../examples/lifecycle/11-rfdetr/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and best .pth checkpoint."""

import json

import numpy as np
from PIL import ImageDraw
from rfdetr import RFDETRNano
import torch

from klygo import files, media, models

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "rfdetr/nano"


def _unwrap_sv(out):
    return out[0] if isinstance(out, (list, tuple)) else out


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = files.load(TRAIN_OUTPUT / "klygo-checkpoint.json", verbose=False)
    architecture = meta["model_config"]

    best_candidates = (
        TRAIN_OUTPUT / "checkpoint_best_total.pth",
        TRAIN_OUTPUT / "checkpoint_best_regular.pth",
        TRAIN_OUTPUT / "checkpoint_best_ema.pth",
        TRAIN_OUTPUT / "checkpoint.pth",
    )
    best_path = next((p for p in best_candidates if files.is_file(p)), None)
    assert best_path is not None, f"Missing best checkpoint in {TRAIN_OUTPUT}"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_path, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pth: {det_best.names}"

    # Native RF-DETR reload parity check
    native_model = RFDETRNano(pretrain_weights=str(best_path), device=device, **architecture)
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_out = _unwrap_sv(native_model.predict([pil_img], threshold=0.05))
    klygo_raw_dir = _unwrap_sv(det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False))
    klygo_raw_best = _unwrap_sv(det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False))

    assert np.allclose(klygo_raw_dir.xyxy, native_out.xyxy, atol=1e-4)
    assert np.allclose(klygo_raw_best.xyxy, native_out.xyxy, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in native_out.xyxy[:2]:
        draw.rectangle(box.tolist(), outline=(0, 255, 255), width=2)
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

- **Source**: [`examples/lifecycle/11-rfdetr/report.py`](../../../examples/lifecycle/11-rfdetr/report.py)

```python
"""Stage 6: Load real RF-DETR logs via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="rfdetr")
    assert len(report["history"]["epoch"]) >= 1
    assert report["best_metrics"], "Expected non-empty best_metrics"

    table = utils.tabulate(report["best_metrics"], title="RF-DETR Nano · Selected Record", show=False)
    assert table.row_count >= 1

    numeric_keys = [
        k for k, v in report["best_metrics"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    plot_metrics = [k for k in ("train/loss", "val/loss", "mAP50-95", "mAP50") if k in report["history"]]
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
        "format": "rfdetr",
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

- **Source**: [`examples/lifecycle/11-rfdetr/benchmark.py`](../../../examples/lifecycle/11-rfdetr/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for RFDETRDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "rfdetr/nano"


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

- **Verified Status**: **PASS (10/10 cases, 5/5 variants)** on Tesla T4 (`cuda:0`), resume `checkpoint_0.ckpt -> checkpoint_1.ckpt`, `mAP50=1.0`, `mAP50-95=1.0`, `fps=29.6`, `latency_avg_ms=33.73`, `PKGS_UNCHANGED=True` (184 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

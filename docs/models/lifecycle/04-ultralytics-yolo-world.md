# Lifecycle Guide 04: `YOLOWorldDetect` (`ultralytics`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `YOLOWorldDetect` (`klygo/models/detection/detectors/ultralytics_yolo_world.py`) |
| Representative Model ID | `ultralytics/yolov8s-worldv2` (8 registered variants) |
| All Registered Variants | `yolov8{s,m,l,x}-worldv2`, `yolov8{s,m,l,x}-world` |
| Environment Profile | `ultralytics` (`Python >= 3.11`, `ultralytics`, plus `post_install` official Ultralytics CLIP fork) |
| Report Format | `yolo` (`results.csv`, `args.yaml`) |
| Weights Source | Ultralytics YOLO-World pretrained checkpoints |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `ultralytics` environment (including the Ultralytics CLIP fork via `post_install` so no runtime package installation occurs) under `artifacts/lifecycle/04-ultralytics-yolo-world/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/04-ultralytics-yolo-world/environment.py

# Stages 2-7 (isolated ultralytics environment Python)
ENV_PY=artifacts/lifecycle/04-ultralytics-yolo-world/environments/ultralytics/bin/python
$ENV_PY examples/lifecycle/04-ultralytics-yolo-world/inference.py
$ENV_PY examples/lifecycle/04-ultralytics-yolo-world/train.py
$ENV_PY examples/lifecycle/04-ultralytics-yolo-world/resume.py
$ENV_PY examples/lifecycle/04-ultralytics-yolo-world/reload.py
$ENV_PY examples/lifecycle/04-ultralytics-yolo-world/report.py
$ENV_PY examples/lifecycle/04-ultralytics-yolo-world/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/environment.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'ultralytics' environment (with CLIP) for YOLOWorldDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "04-ultralytics-yolo-world"
PROFILE = "ultralytics"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import clip, json, sys, torch, ultralytics, klygo; "
        "from ultralytics import YOLOWorld; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'torch': torch.__version__, "
        "'ultralytics': ultralytics.__version__, "
        "'clip_file': clip.__file__, "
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

## Stage 2: Native & Klygo Inference (All 8 Variants)

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/inference.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/inference.py)

```python
"""Stage 2: Native Ultralytics YOLOWorld and Klygo inference verification for all 8 variants."""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "04-ultralytics-yolo-world"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "ultralytics/yolov8s-worldv2",
    "ultralytics/yolov8m-worldv2",
    "ultralytics/yolov8l-worldv2",
    "ultralytics/yolov8x-worldv2",
    "ultralytics/yolov8s-world",
    "ultralytics/yolov8m-world",
    "ultralytics/yolov8l-world",
    "ultralytics/yolov8x-world",
)
PROMPT = ["person", "car"]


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

    # 1. Native YOLOWorld predict with dynamic vocabulary vs Klygo modes
    detector.model.set_classes(PROMPT)
    native_out = detector.model.predict(str(sample_a), device=device, verbose=False)
    raw_out = detector.predict(str(sample_a), prompt=PROMPT, mode="raw", verbose=False)
    hybrid_out = detector.predict(str(sample_a), prompt=PROMPT, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, prompt=PROMPT, mode="native", verbose=False)
    managed_out = detector.predict(sample_a, prompt=PROMPT, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], prompt=PROMPT, mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], prompt=PROMPT, mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], prompt=PROMPT, mode="managed", packed=True, threshold=0.05, verbose=False)

    assert len(raw_out) == len(native_out) == 1
    assert torch.allclose(raw_out[0].boxes.xyxy.cpu(), native_out[0].boxes.xyxy.cpu(), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1 and len(native_mode_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native .plot() + Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    native_bgr = native_out[0].plot()
    media.save(native_vis_path, Image.fromarray(native_bgr[:, :, ::-1]), overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify all remaining 7 registered YOLOWorldDetect variants
    variants_checked = {rep_id: "PASS"}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, device=device)
        out_v = det_v.predict(sample_a, prompt=PROMPT, mode="managed", threshold=0.05, verbose=False)
        assert len(out_v) == 1
        variants_checked[variant_id] = "PASS"
        del det_v
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result = {
        "model_id": rep_id,
        "device": device,
        "prompt": PROMPT,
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

## Stage 3: Native Training (Fixed Vocabulary, Interrupted After Epoch 1)

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/train.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/train.py)

```python
"""Stage 3: Native YOLO-World training (fixed custom vocabulary) interrupted after epoch 1."""

import hashlib
import json

import torch
from ultralytics import YOLOWorld

from examples.training.make_smoke_dataset import make_dataset
from klygo import files

SLUG = "04-ultralytics-yolo-world"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
PROJECT_DIR = BASE_ROOT / "runs"
RUN_NAME = "train_run"
TRAIN_OUTPUT = PROJECT_DIR / RUN_NAME


class _StopAfterEpoch1(Exception):
    """Intentional interruption right after epoch 1 saves full optimizer state."""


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
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    data_yaml = YOLO_DATASET / "data.yaml"
    data_cfg = files.load(data_yaml, verbose=False)
    data_cfg["path"] = str(YOLO_DATASET.resolve())
    files.save(data_yaml, data_cfg, overwrite=True, verbose=False)
    fp = dataset_fingerprint(YOLO_DATASET)
    device = 0 if torch.cuda.is_available() else "cpu"

    native = YOLOWorld("yolov8s-worldv2.pt")
    # Set target vocabulary before fine-tuning (fixes the checkpoint's default classes).
    native.set_classes(["red_object", "green_object"])

    def _interrupt_after_first_epoch(trainer) -> None:
        if trainer.epoch == 0:
            raise _StopAfterEpoch1()

    native.add_callback("on_fit_epoch_end", _interrupt_after_first_epoch)
    try:
        native.train(
            data=str(data_yaml.resolve()),
            epochs=2,
            batch=2,
            imgsz=64,
            device=device,
            seed=42,
            workers=0,
            plots=False,
            project=str(PROJECT_DIR.resolve()),
            name=RUN_NAME,
            exist_ok=True,
            verbose=False,
        )
    except _StopAfterEpoch1:
        pass

    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"
    assert files.is_file(last_pt), f"Expected interrupted checkpoint at {last_pt}"
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    assert ckpt.get("optimizer") is not None, "Expected optimizer state in interrupted last.pt"
    assert ckpt.get("epoch") == 0

    summary = {
        "dataset_sha256": fp,
        "device": f"cuda:{device}" if isinstance(device, int) else device,
        "custom_vocabulary": ["red_object", "green_object"],
        "interrupted_after_epoch": 1,
        "has_optimizer_state": True,
        "artifacts": sorted(p.name for p in files.list_entries(TRAIN_OUTPUT)),
    }
    files.save(PROJECT_DIR / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Native Resume

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/resume.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/resume.py)

```python
"""Stage 4: Fresh-process native YOLO-World resume from interrupted epoch 1 to epoch 2."""

import json

import torch
from ultralytics import YOLOWorld

from klygo import files, reports

SLUG = "04-ultralytics-yolo-world"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"
    assert files.is_file(last_pt), f"Expected interrupted checkpoint from train.py at {last_pt}"

    before_ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    assert before_ckpt.get("optimizer") is not None
    epoch_before = before_ckpt.get("epoch")

    native = YOLOWorld(str(last_pt))
    native.train(resume=True)

    report = reports.load(TRAIN_OUTPUT, format="yolo")
    assert report["history"]["epoch"] == [1, 2], f"Expected resumed epochs [1, 2], got {report['history']['epoch']}"
    assert files.is_file(TRAIN_OUTPUT / "weights" / "best.pt")

    summary = {
        "device": "cuda:0" if torch.cuda.is_available() else "cpu",
        "epoch_index_before_resume": epoch_before,
        "history_epochs": report["history"]["epoch"],
        "best_epoch": report["best_epoch"],
        "best_metrics": report["best_metrics"],
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint Reload & Vocabulary Verification

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/reload.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/reload.py)

```python
"""Stage 5: Fresh-process reload verification for trained YOLO-World vocabulary and prompt contract."""

import json

from PIL import Image
import torch
from ultralytics import YOLOWorld

from klygo import files, media, models

SLUG = "04-ultralytics-yolo-world"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "ultralytics/yolov8s-worldv2"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_pt = TRAIN_OUTPUT / "weights" / "best.pt"
    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_pt, device=device)
    det_last = models.load(MODEL_ID, weights=last_pt, device=device)

    expected_vocab = ["red_object", "green_object"]
    assert det_dir.metadata["model"]["default_classes"] == expected_vocab
    assert list(det_dir.model.names.values()) == expected_vocab
    assert list(det_best.model.names.values()) == expected_vocab
    assert list(det_last.model.names.values()) == expected_vocab

    # Native reload parity check (using trained default vocabulary without explicit prompt)
    native_model = YOLOWorld(str(best_pt))
    native_out = native_model.predict(str(TEST_IMAGE), device=device, verbose=False)
    klygo_raw_dir = det_dir.predict(str(TEST_IMAGE), mode="raw", verbose=False)
    assert torch.allclose(klygo_raw_dir[0].boxes.xyxy.cpu(), native_out[0].boxes.xyxy.cpu(), atol=1e-4)

    # Visualization + explicit prompt check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    managed_prompted = det_best.predict(TEST_IMAGE, prompt=["red_object"], mode="managed", threshold=0.0, verbose=False)
    assert len(managed) == 1 and len(managed_prompted) == 1

    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)
    native_bgr = native_out[0].plot()
    media.save(native_vis, Image.fromarray(native_bgr[:, :, ::-1]), overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size[0] > 0
    assert media.to_pil(media.load(native_vis)[0]).size[0] > 0

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pt", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "default_classes": det_dir.metadata["model"]["default_classes"],
        "native_model_names": det_dir.model.names,
        "artifacts_verified": ["run_dir", "weights/best.pt", "weights/last.pt"],
        "dir_matches_native": True,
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

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/report.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/report.py)

```python
"""Stage 6: Load real YOLO-World training logs via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "04-ultralytics-yolo-world"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="yolo")
    raw_csv = files.load(TRAIN_OUTPUT / "results.csv", verbose=False)

    assert report["history"]["epoch"] == [1, 2], f"Unexpected epochs: {report['history']['epoch']}"
    assert len(raw_csv) == 2
    assert report["best_epoch"] in (1, 2)
    assert "mAP50-95" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="YOLO-World v2 · Selected Record", show=False)
    assert table.row_count >= 1

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=["train/box_loss", "mAP50-95"],
        cols=2,
        best_marker=True,
        show=False,
        save_path=curves_path,
    )
    graphics.bars(
        report,
        metrics=("mAP50-95", "mAP50"),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "yolo",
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

- **Source**: [`examples/lifecycle/04-ultralytics-yolo-world/benchmark.py`](../../../examples/lifecycle/04-ultralytics-yolo-world/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for YOLOWorldDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "04-ultralytics-yolo-world"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "ultralytics/yolov8s-worldv2"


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

- **Verified Status**: **PASS (10/10 cases, 8/8 variants + Class 03 regression)** on Tesla T4 (`cuda:0`), `fps=70.9`, `latency_avg_ms=14.1`, `PKGS_UNCHANGED=True` (75 packages with CLIP installed in `post_install`), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

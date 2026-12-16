# Lifecycle Guide 12: `Detectron2FasterRCNNDetect` (`detectron2`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `Detectron2FasterRCNNDetect` (`klygo/models/detection/detectors/detectron2_faster_rcnn.py`) |
| Representative Model ID | `detectron2/faster-rcnn-r50-fpn` (3 registered variants) |
| All Registered Variants | `detectron2/faster-rcnn-r50-fpn`, `detectron2/faster-rcnn-r101-fpn`, `detectron2/faster-rcnn-x101-fpn` |
| Environment Profile | `detectron2` (`Python >= 3.11`, `torch>=2.7,<3.0`, `torchvision>=0.22,<1.0`, `detectron2` built from source) |
| Report Format | `detectron2` (`metrics.json`) |
| Weights Source | Detectron2 Model Zoo COCO pretrained checkpoints |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `detectron2` environment under `artifacts/lifecycle/12-detectron2-faster-rcnn/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/12-detectron2-faster-rcnn/environment.py

# Stages 2-7 (isolated detectron2 environment Python)
ENV_PY=artifacts/lifecycle/12-detectron2-faster-rcnn/environments/detectron2/bin/python
$ENV_PY examples/lifecycle/12-detectron2-faster-rcnn/inference.py
$ENV_PY examples/lifecycle/12-detectron2-faster-rcnn/train.py
$ENV_PY examples/lifecycle/12-detectron2-faster-rcnn/resume.py
$ENV_PY examples/lifecycle/12-detectron2-faster-rcnn/reload.py
$ENV_PY examples/lifecycle/12-detectron2-faster-rcnn/report.py
$ENV_PY examples/lifecycle/12-detectron2-faster-rcnn/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/environment.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'detectron2' environment for Detectron2FasterRCNNDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "12-detectron2-faster-rcnn"
PROFILE = "detectron2"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, sys, torch, torchvision, detectron2, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'detectron2': detectron2.__version__, "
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

## Stage 2: Native & Klygo Inference (All 3 Variants)

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/inference.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/inference.py)

```python
"""Stage 2: Native Detectron2 Faster R-CNN and Klygo inference verification for all 3 variants."""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "12-detectron2-faster-rcnn"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "detectron2/faster-rcnn-r50-fpn",
    "detectron2/faster-rcnn-r101-fpn",
    "detectron2/faster-rcnn-x101-fpn",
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

    # 1. Native Detectron2 forward vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img], model=detector.model)
    with torch.no_grad():
        native_out = detector.model(native_inputs)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    n_inst = native_out[0]["instances"].to("cpu")
    r_inst = raw_out[0]["instances"].to("cpu")
    assert torch.allclose(r_inst.pred_boxes.tensor, n_inst.pred_boxes.tensor, atol=1e-4)
    assert torch.allclose(r_inst.scores, n_inst.scores, atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1 and len(native_mode_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_inst.pred_boxes.tensor[:3].tolist():
        draw.rectangle(box, outline=(255, 215, 0), width=2)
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

## Stage 3: Native Detectron2 Training (2 Iterations)

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/train.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/train.py)

```python
"""Stage 3: Native Detectron2 DefaultTrainer training (2 iters) with COCOEvaluator."""

import json

from detectron2 import model_zoo
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(
            dataset_name,
            tasks=("bbox",),
            distributed=False,
            output_dir=output_folder or str(files.path(cfg.OUTPUT_DIR) / "evaluation"),
        )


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

    files.mkdir(TRAIN_OUTPUT)
    for split in ("train", "val"):
        register_coco_instances(
            f"klygo_d2_{split}",
            {},
            str(COCO_DATASET / f"annotations/instances_{split}.json"),
            str(COCO_DATASET / "images"),
        )

    DatasetCatalog.get("klygo_d2_train")
    names = MetadataCatalog.get("klygo_d2_train").thing_classes

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_cfg()
    architecture = "COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"
    cfg.merge_from_file(model_zoo.get_config_file(architecture))
    cfg.MODEL.WEIGHTS = model_zoo.get_checkpoint_url(architecture)
    cfg.MODEL.ROI_HEADS.NUM_CLASSES = len(names)
    cfg.MODEL.DEVICE = device
    cfg.DATASETS.TRAIN = ("klygo_d2_train",)
    cfg.DATASETS.TEST = ("klygo_d2_val",)
    cfg.DATALOADER.NUM_WORKERS = 0
    cfg.SOLVER.IMS_PER_BATCH = 2
    cfg.SOLVER.BASE_LR = 0.00025
    cfg.SOLVER.MAX_ITER = 2
    cfg.SOLVER.STEPS = ()
    cfg.SOLVER.CHECKPOINT_PERIOD = 2
    cfg.TEST.EVAL_PERIOD = 2
    cfg.OUTPUT_DIR = str(TRAIN_OUTPUT.resolve())

    with (TRAIN_OUTPUT / "training_config.yaml").open("w", encoding="utf-8") as stream:
        stream.write(cfg.dump())
    files.save(
        TRAIN_OUTPUT / "klygo-checkpoint.json",
        {"names": dict(enumerate(names)), "model_config": "training_config.yaml"},
        overwrite=True,
        verbose=False,
    )

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()

    assert files.is_file(TRAIN_OUTPUT / "model_final.pth")
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    assert files.is_file(TRAIN_OUTPUT / "metrics.json")

    summary = {
        "device": device,
        "names": dict(enumerate(names)),
        "max_iter": cfg.SOLVER.MAX_ITER,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/resume.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/resume.py)

```python
"""Stage 4: Fresh-process Detectron2 DefaultTrainer resume (iter 2 -> 4)."""

import json

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from detectron2.data.datasets import register_coco_instances
from detectron2.engine import DefaultTrainer
from detectron2.evaluation import COCOEvaluator
import torch

from klygo import files

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


class Trainer(DefaultTrainer):
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        return COCOEvaluator(
            dataset_name,
            tasks=("bbox",),
            distributed=False,
            output_dir=output_folder or str(files.path(cfg.OUTPUT_DIR) / "evaluation"),
        )


def main() -> None:
    assert files.is_file(TRAIN_OUTPUT / "last_checkpoint")
    for split in ("train", "val"):
        register_coco_instances(
            f"klygo_d2_{split}",
            {},
            str(COCO_DATASET / f"annotations/instances_{split}.json"),
            str(COCO_DATASET / "images"),
        )
    DatasetCatalog.get("klygo_d2_train")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = get_cfg()
    cfg.merge_from_file(str(TRAIN_OUTPUT / "training_config.yaml"))
    cfg.MODEL.DEVICE = device
    cfg.SOLVER.MAX_ITER = 4
    cfg.SOLVER.CHECKPOINT_PERIOD = 2
    cfg.TEST.EVAL_PERIOD = 2
    cfg.OUTPUT_DIR = str(TRAIN_OUTPUT.resolve())

    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=True)
    iter_before = trainer.start_iter
    trainer.train()

    assert iter_before >= 2, f"Expected start_iter >= 2 on resume, got {iter_before}"
    assert trainer.iter >= 3, f"Expected trainer.iter >= 3 after resume, got {trainer.iter}"

    summary = {
        "device": device,
        "iter_before_resume": iter_before,
        "iter_after_resume": trainer.iter + 1,
        "last_checkpoint": (TRAIN_OUTPUT / "last_checkpoint").read_text(encoding="utf-8").strip(),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint Reload

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/reload.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and model_final.pth."""

import json

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "detectron2/faster-rcnn-r50-fpn"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    final_path = TRAIN_OUTPUT / "model_final.pth"
    assert files.is_file(final_path)

    expected_names = {0: "red_object", 1: "green_object"}
    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_final = models.load(
        MODEL_ID,
        weights=final_path,
        model_config=TRAIN_OUTPUT / "training_config.yaml",
        class_names=expected_names,
        device=device,
    )

    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_final.names == expected_names, f"Unexpected names from model_final.pth: {det_final.names}"

    # Native Detectron2 reload parity check
    cfg = get_cfg()
    cfg.merge_from_file(str(TRAIN_OUTPUT / "training_config.yaml"))
    cfg.MODEL.DEVICE = device
    native_model = build_model(cfg)
    DetectionCheckpointer(native_model).load(str(final_path))
    native_model.eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_dir.input_hook([pil_img], model=native_model)
    with torch.no_grad():
        native_out = native_model(native_inputs)

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_final = det_final.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    n_inst = native_out[0]["instances"].to("cpu")
    assert torch.allclose(klygo_raw_dir[0]["instances"].to("cpu").pred_boxes.tensor, n_inst.pred_boxes.tensor, atol=1e-4)
    assert torch.allclose(klygo_raw_final[0]["instances"].to("cpu").pred_boxes.tensor, n_inst.pred_boxes.tensor, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_inst.pred_boxes.tensor[:2].tolist():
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
        "artifacts_verified": ["run_dir", "model_final.pth"],
        "dir_matches_native": True,
        "final_matches_native": True,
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

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/report.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/report.py)

```python
"""Stage 6: Load real Detectron2 metrics.json via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="detectron2")
    assert report["best_metrics"], "Expected non-empty best_metrics from Detectron2 metrics.json"

    table = utils.tabulate(report["best_metrics"], title="Detectron2 Faster R-CNN · Selected Record", show=False)
    assert table.row_count >= 1

    numeric_keys = [
        k for k, v in report["best_metrics"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    plot_metrics = [k for k in ("mAP50-95", "mAP50", "total_loss", "loss_cls") if k in report["history"]]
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
        "format": "detectron2",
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

- **Source**: [`examples/lifecycle/12-detectron2-faster-rcnn/benchmark.py`](../../../examples/lifecycle/12-detectron2-faster-rcnn/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for Detectron2FasterRCNNDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "detectron2/faster-rcnn-r50-fpn"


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

- **Verified Status**: **PASS (10/10 cases, 3/3 variants)** on Tesla T4 (`cuda:0`), resume `iter 2 -> 5`, `mAP50=0.1`, `mAP50-95=0.02`, `fps=9.9`, `latency_avg_ms=100.96`, `PKGS_UNCHANGED=True` (83 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

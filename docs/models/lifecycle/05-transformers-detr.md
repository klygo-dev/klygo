# Lifecycle Guide 05: `DETRDetect` (`transformers`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `DETRDetect` (`klygo/models/detection/detectors/huggingface_detr.py`) |
| Representative Model ID | `huggingface/detr-resnet-50` (4 registered variants) |
| All Registered Variants | `huggingface/detr-resnet-50`, `huggingface/detr-resnet-50-dc5`, `huggingface/detr-resnet-101`, `huggingface/detr-resnet-101-dc5` |
| Environment Profile | `transformers` (`Python >= 3.11`, `torch>=2.7,<3.0`, `torchvision>=0.22,<1.0`, `transformers==4.57.1`, `timm>=1.0.11`, `accelerate>=1.5.2`, `pycocotools`) |
| Report Format | `transformers` (`trainer_state.json`; `report_to=[]` requires no TensorBoard) |
| Weights Source | Hugging Face Hub (`facebook/detr-*`) |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, FP32 `fp16=False`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `transformers` environment (`transformers==4.57.1`, `torchvision`, `pycocotools`, `timm`, `accelerate`, core `klygo`) under `artifacts/lifecycle/05-transformers-detr/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/05-transformers-detr/environment.py

# Stages 2-7 (isolated transformers environment Python)
ENV_PY=artifacts/lifecycle/05-transformers-detr/environments/transformers/bin/python
$ENV_PY examples/lifecycle/05-transformers-detr/inference.py
$ENV_PY examples/lifecycle/05-transformers-detr/train.py
$ENV_PY examples/lifecycle/05-transformers-detr/resume.py
$ENV_PY examples/lifecycle/05-transformers-detr/reload.py
$ENV_PY examples/lifecycle/05-transformers-detr/report.py
$ENV_PY examples/lifecycle/05-transformers-detr/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/05-transformers-detr/environment.py`](../../../examples/lifecycle/05-transformers-detr/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'transformers' environment for DETRDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "05-transformers-detr"
PROFILE = "transformers"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import importlib.metadata, json, sys, torch, torchvision, transformers, timm, accelerate, pycocotools, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
        "'transformers': transformers.__version__, "
        "'timm': timm.__version__, "
        "'accelerate': accelerate.__version__, "
        "'pycocotools': importlib.metadata.version('pycocotools'), "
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

## Stage 2: Native & Klygo Inference (All 4 Variants)

- **Source**: [`examples/lifecycle/05-transformers-detr/inference.py`](../../../examples/lifecycle/05-transformers-detr/inference.py)

```python
"""Stage 2: Native Transformers DETR and Klygo inference verification for all 4 DETRDetect variants."""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "05-transformers-detr"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "huggingface/detr-resnet-50",
    "huggingface/detr-resnet-50-dc5",
    "huggingface/detr-resnet-101",
    "huggingface/detr-resnet-101-dc5",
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

    # 1. Native Transformers forward + post_process vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.processor(images=[pil_img], return_tensors="pt").to(device)
    with torch.no_grad():
        native_out = detector.model(**native_inputs)
    native_pp = detector.processor.post_process_object_detection(
        native_out, threshold=0.05, target_sizes=[pil_img.size[::-1]]
    )

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert len(raw_out) == len(native_pp) == 1
    assert torch.allclose(raw_out[0]["boxes"].cpu(), native_pp[0]["boxes"].cpu(), atol=1e-4)
    assert torch.allclose(raw_out[0]["scores"].cpu(), native_pp[0]["scores"].cpu(), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1 and len(native_mode_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native post_process + PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    pp = detector.processor.post_process_object_detection(
        native_out, threshold=0.05, target_sizes=[pil_img.size[::-1]]
    )[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in pp["boxes"][:3].detach().cpu().tolist():
        draw.rectangle(box, outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify all remaining 3 registered DETRDetect variants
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

## Stage 3: Native Training (Epoch 1)

- **Source**: [`examples/lifecycle/05-transformers-detr/train.py`](../../../examples/lifecycle/05-transformers-detr/train.py)

```python
"""Stage 3: Native Hugging Face Trainer DETR training (epoch 1) with COCOeval and export."""

import hashlib
import json

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torchvision.datasets import CocoDetection
import transformers
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
PRETRAINED = "facebook/detr-resnet-50"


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

    train_dataset = CocoDetection(
        str(COCO_DATASET / "images"), str(COCO_DATASET / "annotations/instances_train.json")
    )
    val_dataset = CocoDetection(
        str(COCO_DATASET / "images"), str(COCO_DATASET / "annotations/instances_val.json")
    )
    category_ids = sorted(train_dataset.coco.cats)
    category_to_label = {cid: index for index, cid in enumerate(category_ids)}
    names = {index: train_dataset.coco.cats[cid]["name"] for index, cid in enumerate(category_ids)}

    processor = AutoImageProcessor.from_pretrained(PRETRAINED)
    model = AutoModelForObjectDetection.from_pretrained(
        PRETRAINED,
        id2label=names,
        label2id={name: cid for cid, name in names.items()},
        ignore_mismatched_sizes=True,
    )
    before = [p.detach().cpu().clone() for p in model.parameters() if p.requires_grad]

    def collate(items):
        images, targets = [], []
        for index, (image, annotations) in enumerate(items):
            images.append(image)
            targets.append(
                {
                    "image_id": annotations[0]["image_id"] if annotations else index,
                    "annotations": [
                        {**row, "category_id": category_to_label[row["category_id"]]}
                        for row in annotations
                    ],
                }
            )
        return processor(images=images, annotations=targets, return_tensors="pt")

    class ValidationAP(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            records = []
            was_training = model.training
            model.eval()
            try:
                with torch.inference_mode():
                    for index, (image, _) in enumerate(val_dataset):
                        inputs = processor(images=image, return_tensors="pt").to(model.device)
                        result = processor.post_process_object_detection(
                            model(**inputs),
                            threshold=0.001,
                            target_sizes=[image.size[::-1]],
                        )[0]
                        for i in result["scores"].argsort(descending=True)[:100]:
                            x1, y1, x2, y2 = result["boxes"][i].tolist()
                            records.append(
                                {
                                    "image_id": val_dataset.ids[index],
                                    "category_id": category_ids[int(result["labels"][i])],
                                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                                    "score": float(result["scores"][i]),
                                }
                            )
            finally:
                model.train(was_training)
            if records:
                predictions = val_dataset.coco.loadRes(records)
            else:
                predictions = COCO()
                predictions.dataset = {**val_dataset.coco.dataset, "annotations": []}
                predictions.createIndex()
            evaluator = COCOeval(val_dataset.coco, predictions, "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            recorded = {
                "eval_map": float(evaluator.stats[0]),
                "eval_map_50": float(evaluator.stats[1]),
            }
            metrics.update(recorded)
            self.trainer.log(recorded)
            return control

    files.mkdir(TRAIN_OUTPUT)
    files.save(
        TRAIN_OUTPUT / "training_manifest.json",
        {"dataset_sha256": fp, "pretrained": PRETRAINED, "transformers": transformers.__version__},
        overwrite=True,
        verbose=False,
    )

    use_cuda = torch.cuda.is_available()
    arguments = TrainingArguments(
        output_dir=str(TRAIN_OUTPUT),
        num_train_epochs=1,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_map",
        greater_is_better=True,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=[],
        seed=42,
        data_seed=42,
        fp16=False,
        use_cpu=not use_cuda,
        dataloader_num_workers=0,
        save_total_limit=2,
    )
    callback = ValidationAP()
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate,
        processing_class=processor,
        callbacks=[callback],
    )
    callback.trainer = trainer
    trainer.train()
    trainer.save_state()

    after = [p.detach().cpu() for p in model.parameters() if p.requires_grad]
    weight_delta = sum(float((a - b).abs().sum()) for a, b in zip(after, before))
    assert weight_delta > 0.0, "Model parameters did not update during training"

    checkpoints = sorted(p for p in files.list_entries(TRAIN_OUTPUT) if p.name.startswith("checkpoint-"))
    assert checkpoints, "Expected at least one checkpoint-* directory"
    assert files.is_file(TRAIN_OUTPUT / "trainer_state.json")

    summary = {
        "dataset_sha256": fp,
        "transformers": transformers.__version__,
        "device": "cuda:0" if use_cuda else "cpu",
        "weight_delta": round(weight_delta, 6),
        "checkpoints": [p.name for p in checkpoints],
        "global_step": trainer.state.global_step,
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume & Export

- **Source**: [`examples/lifecycle/05-transformers-detr/resume.py`](../../../examples/lifecycle/05-transformers-detr/resume.py)

```python
"""Stage 4: Fresh-process Hugging Face Trainer resume (epoch 1 -> 2) and export for DETRDetect."""

import json

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torchvision.datasets import CocoDetection
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from klygo import files

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
PRETRAINED = "facebook/detr-resnet-50"


def main() -> None:
    checkpoints = sorted(p for p in files.list_entries(TRAIN_OUTPUT) if p.name.startswith("checkpoint-"))
    assert checkpoints, f"Expected checkpoint-* directory from train.py in {TRAIN_OUTPUT}"
    resume_dir = checkpoints[-1]
    state_before = files.load(TRAIN_OUTPUT / "trainer_state.json", verbose=False)
    step_before = state_before["global_step"]

    train_dataset = CocoDetection(
        str(COCO_DATASET / "images"), str(COCO_DATASET / "annotations/instances_train.json")
    )
    val_dataset = CocoDetection(
        str(COCO_DATASET / "images"), str(COCO_DATASET / "annotations/instances_val.json")
    )
    category_ids = sorted(train_dataset.coco.cats)
    category_to_label = {cid: index for index, cid in enumerate(category_ids)}
    names = {index: train_dataset.coco.cats[cid]["name"] for index, cid in enumerate(category_ids)}

    processor = AutoImageProcessor.from_pretrained(PRETRAINED)
    model = AutoModelForObjectDetection.from_pretrained(
        PRETRAINED,
        id2label=names,
        label2id={name: cid for cid, name in names.items()},
        ignore_mismatched_sizes=True,
    )

    def collate(items):
        images, targets = [], []
        for index, (image, annotations) in enumerate(items):
            images.append(image)
            targets.append(
                {
                    "image_id": annotations[0]["image_id"] if annotations else index,
                    "annotations": [
                        {**row, "category_id": category_to_label[row["category_id"]]}
                        for row in annotations
                    ],
                }
            )
        return processor(images=images, annotations=targets, return_tensors="pt")

    class ValidationAP(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            records = []
            was_training = model.training
            model.eval()
            try:
                with torch.inference_mode():
                    for index, (image, _) in enumerate(val_dataset):
                        inputs = processor(images=image, return_tensors="pt").to(model.device)
                        result = processor.post_process_object_detection(
                            model(**inputs),
                            threshold=0.001,
                            target_sizes=[image.size[::-1]],
                        )[0]
                        for i in result["scores"].argsort(descending=True)[:100]:
                            x1, y1, x2, y2 = result["boxes"][i].tolist()
                            records.append(
                                {
                                    "image_id": val_dataset.ids[index],
                                    "category_id": category_ids[int(result["labels"][i])],
                                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                                    "score": float(result["scores"][i]),
                                }
                            )
            finally:
                model.train(was_training)
            if records:
                predictions = val_dataset.coco.loadRes(records)
            else:
                predictions = COCO()
                predictions.dataset = {**val_dataset.coco.dataset, "annotations": []}
                predictions.createIndex()
            evaluator = COCOeval(val_dataset.coco, predictions, "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            recorded = {
                "eval_map": float(evaluator.stats[0]),
                "eval_map_50": float(evaluator.stats[1]),
            }
            metrics.update(recorded)
            self.trainer.log(recorded)
            return control

    use_cuda = torch.cuda.is_available()
    arguments = TrainingArguments(
        output_dir=str(TRAIN_OUTPUT),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_map",
        greater_is_better=True,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=[],
        seed=42,
        data_seed=42,
        fp16=False,
        use_cpu=not use_cuda,
        dataloader_num_workers=0,
        save_total_limit=2,
    )
    callback = ValidationAP()
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate,
        processing_class=processor,
        callbacks=[callback],
    )
    callback.trainer = trainer
    trainer.train(resume_from_checkpoint=str(resume_dir))
    trainer.save_state()

    export_dir = TRAIN_OUTPUT / "export"
    trainer.save_model(str(export_dir))
    processor.save_pretrained(str(export_dir))

    state_after = files.load(TRAIN_OUTPUT / "trainer_state.json", verbose=False)
    step_after = state_after["global_step"]
    assert step_after > step_before, f"Expected global_step to advance: {step_before} -> {step_after}"
    assert files.is_file(export_dir / "config.json")
    assert files.is_file(export_dir / "preprocessor_config.json")

    summary = {
        "device": "cuda:0" if use_cuda else "cpu",
        "resumed_from": resume_dir.name,
        "step_before_resume": step_before,
        "step_after_resume": step_after,
        "log_history_entries": len(state_after.get("log_history", [])),
        "export_files": sorted(p.name for p in files.list_entries(export_dir)),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint & Export Reload

- **Source**: [`examples/lifecycle/05-transformers-detr/reload.py`](../../../examples/lifecycle/05-transformers-detr/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory, export/, and checkpoint-*."""

import json

from PIL import ImageDraw
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from klygo import files, media, models

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "huggingface/detr-resnet-50"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    export_dir = TRAIN_OUTPUT / "export"
    checkpoints = sorted(p for p in files.list_entries(TRAIN_OUTPUT) if p.name.startswith("checkpoint-"))
    assert checkpoints, "Expected checkpoint-* directory"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_export = models.load(MODEL_ID, weights=export_dir, device=device)
    det_ckpt = models.load(MODEL_ID, weights=checkpoints[-1], device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_export.names == expected_names, f"Unexpected names from export/: {det_export.names}"
    assert det_ckpt.names == expected_names, f"Unexpected names from checkpoint: {det_ckpt.names}"

    # Native Transformers reload parity check
    native_proc = AutoImageProcessor.from_pretrained(str(export_dir))
    native_model = AutoModelForObjectDetection.from_pretrained(str(export_dir)).to(device).eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = native_proc(images=[pil_img], return_tensors="pt").to(device)
    with torch.no_grad():
        native_out = native_model(**native_inputs)
    native_pp = native_proc.post_process_object_detection(
        native_out, threshold=0.05, target_sizes=[pil_img.size[::-1]]
    )

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_export = det_export.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    assert torch.allclose(klygo_raw_dir[0]["boxes"].cpu(), native_pp[0]["boxes"].cpu(), atol=1e-4)
    assert torch.allclose(klygo_raw_export[0]["boxes"].cpu(), native_pp[0]["boxes"].cpu(), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    pp = native_proc.post_process_object_detection(native_out, threshold=0.05, target_sizes=[pil_img.size[::-1]])[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in pp["boxes"][:2].detach().cpu().tolist():
        draw.rectangle(box, outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist_dir", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "export", checkpoints[-1].name],
        "dir_matches_native": True,
        "export_matches_native": True,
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

- **Source**: [`examples/lifecycle/05-transformers-detr/report.py`](../../../examples/lifecycle/05-transformers-detr/report.py)

```python
"""Stage 6: Load real Transformers trainer_state.json via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="transformers", best="mAP50-95")
    raw_state = files.load(TRAIN_OUTPUT / "trainer_state.json", verbose=False)

    assert len(raw_state.get("log_history", [])) >= 2
    assert "mAP50-95" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="DETR · Selected Record", show=False)
    assert table.row_count >= 1

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=["train/loss", "val/loss"],
        cols=2,
        best_marker=True,
        show=False,
        save_path=curves_path,
    )
    graphics.bars(
        report,
        metrics=("mAP50-95", "val/loss"),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "transformers",
        "axis": report["config"]["axis"],
        "best_epoch": report["best_epoch"],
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

- **Source**: [`examples/lifecycle/05-transformers-detr/benchmark.py`](../../../examples/lifecycle/05-transformers-detr/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for DETRDetect."""

import json
import sys

import torch

from klygo import files, models

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "huggingface/detr-resnet-50"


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

- **Verified Status**: **PASS (10/10 cases, 4/4 variants)** on Tesla T4 (`cuda:0`, `transformers==4.57.1`, `report_to=[]`, `fp16=False`), `fps=9.7`, `latency_avg_ms=102.59`, `PKGS_UNCHANGED=True` (71 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

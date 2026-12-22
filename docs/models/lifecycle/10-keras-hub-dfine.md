# Lifecycle Guide 10: `DFineDetect` (`keras-hub`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `DFineDetect` (`klygo/models/detection/detectors/keras_hub_dfine.py`) |
| Representative Model ID | `keras-hub/dfine-nano-coco` (5 registered variants) |
| All Registered Variants | `keras-hub/dfine-nano-coco`, `keras-hub/dfine-small-coco`, `keras-hub/dfine-medium-coco`, `keras-hub/dfine-large-coco`, `keras-hub/dfine-xlarge-coco` |
| Environment Profile | `keras-hub` (`Python >= 3.11`, `torch>=2.7,<3.0`, `keras-hub`) |
| Report Format | `keras` (`history.csv` via `keras.callbacks.CSVLogger`) |
| Weights Source | KerasHub pretrained COCO presets (`dfine_*_coco`) |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, `KERAS_BACKEND=torch`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `keras-hub` environment under `artifacts/lifecycle/10-keras-hub-dfine/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/10-keras-hub-dfine/environment.py

# Stages 2-7 (isolated keras-hub environment Python)
ENV_PY=artifacts/lifecycle/10-keras-hub-dfine/environments/keras-hub/bin/python
$ENV_PY examples/lifecycle/10-keras-hub-dfine/inference.py
$ENV_PY examples/lifecycle/10-keras-hub-dfine/train.py
$ENV_PY examples/lifecycle/10-keras-hub-dfine/resume.py
$ENV_PY examples/lifecycle/10-keras-hub-dfine/reload.py
$ENV_PY examples/lifecycle/10-keras-hub-dfine/report.py
$ENV_PY examples/lifecycle/10-keras-hub-dfine/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/environment.py`](../../../examples/lifecycle/10-keras-hub-dfine/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'keras-hub' environment for DFineDetect."""

import json
import subprocess

from klygo import environments, files

SLUG = "10-keras-hub-dfine"
PROFILE = "keras-hub"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, os, sys; "
        "os.environ['KERAS_BACKEND'] = 'torch'; "
        "import keras, keras_hub, torch, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'keras': keras.__version__, "
        "'keras_hub': keras_hub.__version__, "
        "'keras_backend': keras.backend.backend(), "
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

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/inference.py`](../../../examples/lifecycle/10-keras-hub-dfine/inference.py)

```python
"""Stage 2: Native KerasHub D-FINE and Klygo inference verification for all 5 variants."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "10-keras-hub-dfine"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "keras-hub/dfine-nano-coco",
    "keras-hub/dfine-small-coco",
    "keras-hub/dfine-medium-coco",
    "keras-hub/dfine-large-coco",
    "keras-hub/dfine-xlarge-coco",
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

    # 1. Native KerasHub forward vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img])
    native_out = detector.model(native_inputs, training=False)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert set(raw_out.keys()) == set(native_out.keys())
    for key in native_out:
        val_r = raw_out[key]
        val_n = native_out[key]
        if hasattr(val_r, "shape"):
            assert np.allclose(ops.convert_to_numpy(val_r), ops.convert_to_numpy(val_n), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert isinstance(native_mode_out, dict)
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native decoded visualization and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    decoded = detector.model.decode_predictions(native_out, native_inputs)
    boxes = ops.convert_to_numpy(decoded["boxes"])[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in boxes[:3]:
        x1, y1, x2, y2 = box
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1, y1, x2, y2], outline=(255, 215, 0), width=2)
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
        "keras_backend": keras.backend.backend(),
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

## Stage 3: Native KerasHub D-FINE Training (Epoch 1)

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/train.py`](../../../examples/lifecycle/10-keras-hub-dfine/train.py)

```python
"""Stage 3: Native KerasHub DFineObjectDetector compile/fit training (epoch 1)."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_hub
import numpy as np
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "10-keras-hub-dfine"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def make_model(classes: int):
    encoder = keras_hub.models.HGNetV2Backbone(
        stem_channels=[3, 16, 16],
        stackwise_stage_filters=[
            [16, 16, 64, 1, 3, 3],
            [64, 32, 256, 1, 3, 3],
            [256, 64, 512, 2, 3, 5],
            [512, 128, 1024, 1, 3, 5],
        ],
        apply_downsample=[False, True, True, True],
        use_lightweight_conv_block=[False, False, True, True],
        depths=[1, 1, 2, 1],
        hidden_sizes=[64, 256, 512, 1024],
        embedding_size=16,
        use_learnable_affine_block=True,
        hidden_act="relu",
        image_shape=(128, 128, 3),
        out_features=["stage3", "stage4"],
    )
    backbone = keras_hub.models.DFineBackbone(
        backbone=encoder,
        decoder_in_channels=[128, 128],
        encoder_hidden_dim=128,
        num_denoising=0,
        num_labels=classes,
        hidden_dim=128,
        learn_initial_query=False,
        num_queries=10,
        anchor_image_size=(128, 128),
        feat_strides=[16, 32],
        num_feature_levels=2,
        encoder_in_channels=[512, 1024],
        encode_proj_layers=[1],
        num_attention_heads=8,
        encoder_ffn_dim=512,
        num_encoder_layers=1,
        hidden_expansion=0.34,
        depth_multiplier=0.5,
        eval_idx=-1,
        num_decoder_layers=3,
        decoder_attention_heads=8,
        decoder_ffn_dim=512,
        decoder_n_points=[6, 6],
        lqe_hidden_dim=64,
        num_lqe_layers=2,
        out_features=["stage3", "stage4"],
        image_shape=(128, 128, 3),
    )
    converter = keras_hub.layers.DFineImageConverter(
        image_size=(128, 128),
        scale=1.0 / 255,
        crop_to_aspect_ratio=False,
        bounding_box_format="xyxy",
    )
    processor = keras_hub.models.DFineObjectDetectorPreprocessor(image_converter=converter)
    model = keras_hub.models.DFineObjectDetector(
        backbone,
        num_classes=classes,
        bounding_box_format="xyxy",
        preprocessor=processor,
    )
    return model, processor


def batch(frames, converter):
    non_empty = [f for f in frames if len(f) > 0]
    count = max(1, max(len(frame) for frame in non_empty))
    boxes = np.zeros((len(non_empty), count, 4), dtype=np.float32)
    labels = np.full((len(non_empty), count), -1, dtype=np.int32)
    images = []
    for index, frame in enumerate(non_empty):
        pixels = np.asarray(frame.image[..., ::-1], dtype=np.float32)[None]
        images.append(ops.convert_to_numpy(converter(pixels))[0])
        coordinates = keras.utils.bounding_boxes.convert_format(
            np.asarray(frame.xyxy, dtype=np.float32),
            source="xyxy",
            target="center_xywh",
        )
        width, height = frame.image_size
        boxes[index, : len(frame)] = ops.convert_to_numpy(coordinates) / [width, height, width, height]
        labels[index, : len(frame)] = frame.class_ids
    return (np.stack(images), {"boxes": boxes, "labels": labels})


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    dataset_hash = {
        str(files.relative(path, YOLO_DATASET)): files.hash(path, algorithm="sha256")
        for path in sorted(files.find(YOLO_DATASET, "*", recursive=True))
        if files.is_file(path) and files.extension(path) != ".cache"
    }
    raw_names = files.load(YOLO_DATASET / "data.yaml", verbose=False)["names"]
    names = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
    names = {int(cid): name for cid, name in names.items()}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    files.mkdir(TRAIN_OUTPUT)
    keras.utils.set_random_seed(42)

    state = {"epoch": 0, "best": None, "best_epoch": None, "dataset_sha256": dataset_hash}
    model, processor = make_model(len(names))
    model.compile(optimizer=keras.optimizers.Adam(0.0001), jit_compile=False)
    model.to(device)
    before = [ops.convert_to_numpy(w).copy() for w in model.trainable_weights]

    train_frames = datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False)
    val_frames = datasets.load(YOLO_DATASET, images_dir="images/val", labels_dir="labels/val", verbose=False)
    train_data = batch(train_frames, processor.image_converter)
    val_data = batch(val_frames, processor.image_converter)
    files.save(TRAIN_OUTPUT / "klygo-checkpoint.json", {"names": names}, overwrite=True, verbose=False)

    class SaveNative(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            score = float(logs["val_loss"])
            if not np.isfinite(score):
                raise FloatingPointError("D-FINE validation loss is not finite")
            improved = state["best"] is None or score < state["best"]
            self.model.preprocessor = processor
            try:
                self.model.save(TRAIN_OUTPUT / "last.keras")
                files.save(str(TRAIN_OUTPUT / "last.keras") + ".json", {"names": names}, overwrite=True, verbose=False)
                if improved:
                    self.model.save(TRAIN_OUTPUT / "best.keras")
                    files.save(str(TRAIN_OUTPUT / "best.keras") + ".json", {"names": names}, overwrite=True, verbose=False)
            finally:
                self.model.preprocessor = None
            state["epoch"] = epoch + 1
            if improved:
                state["best"] = score
                state["best_epoch"] = epoch + 1
            files.save(TRAIN_OUTPUT / "training_state.json", state, overwrite=True, verbose=False)

    model.preprocessor = None
    try:
        model.fit(
            *train_data,
            validation_data=val_data,
            epochs=1,
            initial_epoch=0,
            batch_size=2,
            verbose=0,
            callbacks=[
                SaveNative(),
                keras.callbacks.CSVLogger(str(TRAIN_OUTPUT / "history.csv"), append=False),
            ],
        )
    finally:
        model.preprocessor = processor

    after = [ops.convert_to_numpy(w) for w in model.trainable_weights]
    weight_delta = sum(float(np.abs(a - b).sum()) for a, b in zip(after, before))
    assert weight_delta > 0.0, "Model weights did not update during training"
    assert files.is_file(TRAIN_OUTPUT / "last.keras")
    assert files.is_file(TRAIN_OUTPUT / "best.keras")
    assert files.is_file(TRAIN_OUTPUT / "history.csv")

    summary = {
        "device": device,
        "keras_backend": keras.backend.backend(),
        "epoch": state["epoch"],
        "iterations": int(ops.convert_to_numpy(model.optimizer.iterations)),
        "weight_delta": round(weight_delta, 6),
        "best_epoch": state["best_epoch"],
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/resume.py`](../../../examples/lifecycle/10-keras-hub-dfine/resume.py)

```python
"""Stage 4: Fresh-process KerasHub DFineObjectDetector resume (epoch 1 -> 2)."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_hub  # noqa: F401
import numpy as np
import torch

from klygo import datasets, files

SLUG = "10-keras-hub-dfine"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def batch(frames, converter):
    non_empty = [f for f in frames if len(f) > 0]
    count = max(1, max(len(frame) for frame in non_empty))
    boxes = np.zeros((len(non_empty), count, 4), dtype=np.float32)
    labels = np.full((len(non_empty), count), -1, dtype=np.int32)
    images = []
    for index, frame in enumerate(non_empty):
        pixels = np.asarray(frame.image[..., ::-1], dtype=np.float32)[None]
        images.append(ops.convert_to_numpy(converter(pixels))[0])
        coordinates = keras.utils.bounding_boxes.convert_format(
            np.asarray(frame.xyxy, dtype=np.float32),
            source="xyxy",
            target="center_xywh",
        )
        width, height = frame.image_size
        boxes[index, : len(frame)] = ops.convert_to_numpy(coordinates) / [width, height, width, height]
        labels[index, : len(frame)] = frame.class_ids
    return (np.stack(images), {"boxes": boxes, "labels": labels})


def main() -> None:
    resume_path = TRAIN_OUTPUT / "last.keras"
    assert files.is_file(resume_path), f"Missing checkpoint: {resume_path}"
    state = files.load(TRAIN_OUTPUT / "training_state.json", verbose=False)

    dataset_hash = {
        str(files.relative(path, YOLO_DATASET)): files.hash(path, algorithm="sha256")
        for path in sorted(files.find(YOLO_DATASET, "*", recursive=True))
        if files.is_file(path) and files.extension(path) != ".cache"
    }
    assert state["dataset_sha256"] == dataset_hash, "Dataset fingerprint mismatch on resume"

    raw_names = files.load(YOLO_DATASET / "data.yaml", verbose=False)["names"]
    names = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
    names = {int(cid): name for cid, name in names.items()}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    keras.utils.set_random_seed(42)

    model = keras.saving.load_model(resume_path, compile=False)
    processor = model.preprocessor
    model.compile(optimizer=keras.optimizers.Adam(0.0001), jit_compile=False)
    model.optimizer.build(model.trainable_variables)
    model.load_weights(resume_path)
    model.to(device)

    iter_before = int(ops.convert_to_numpy(model.optimizer.iterations))
    epoch_before = state["epoch"]

    train_frames = datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False)
    val_frames = datasets.load(YOLO_DATASET, images_dir="images/val", labels_dir="labels/val", verbose=False)
    train_data = batch(train_frames, processor.image_converter)
    val_data = batch(val_frames, processor.image_converter)

    class SaveNative(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            score = float(logs["val_loss"])
            if not np.isfinite(score):
                raise FloatingPointError("D-FINE validation loss is not finite")
            improved = state["best"] is None or score < state["best"]
            self.model.preprocessor = processor
            try:
                self.model.save(TRAIN_OUTPUT / "last.keras")
                files.save(str(TRAIN_OUTPUT / "last.keras") + ".json", {"names": names}, overwrite=True, verbose=False)
                if improved:
                    self.model.save(TRAIN_OUTPUT / "best.keras")
                    files.save(str(TRAIN_OUTPUT / "best.keras") + ".json", {"names": names}, overwrite=True, verbose=False)
            finally:
                self.model.preprocessor = None
            state["epoch"] = epoch + 1
            if improved:
                state["best"] = score
                state["best_epoch"] = epoch + 1
            files.save(TRAIN_OUTPUT / "training_state.json", state, overwrite=True, verbose=False)

    model.preprocessor = None
    try:
        model.fit(
            *train_data,
            validation_data=val_data,
            epochs=2,
            initial_epoch=epoch_before,
            batch_size=2,
            verbose=0,
            callbacks=[
                SaveNative(),
                keras.callbacks.CSVLogger(str(TRAIN_OUTPUT / "history.csv"), append=True),
            ],
        )
    finally:
        model.preprocessor = processor

    iter_after = int(ops.convert_to_numpy(model.optimizer.iterations))
    assert state["epoch"] == 2, f"Expected epoch 2, got {state['epoch']}"
    assert iter_after > iter_before, f"Expected optimizer iterations to advance: {iter_before} -> {iter_after}"

    summary = {
        "device": device,
        "epoch_before_resume": epoch_before,
        "epoch_after_resume": state["epoch"],
        "iterations_before_resume": iter_before,
        "iterations_after_resume": iter_after,
        "best_epoch": state["best_epoch"],
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint Reload

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/reload.py`](../../../examples/lifecycle/10-keras-hub-dfine/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory, best.keras, and last.keras."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_hub  # noqa: F401
import numpy as np
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "10-keras-hub-dfine"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras-hub/dfine-nano-coco"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_path = TRAIN_OUTPUT / "best.keras"
    last_path = TRAIN_OUTPUT / "last.keras"
    assert files.is_file(best_path) and files.is_file(last_path)

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_path, device=device)
    det_last = models.load(MODEL_ID, weights=last_path, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.keras: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.keras: {det_last.names}"

    # Native KerasHub reload parity check
    native_model = keras.saving.load_model(best_path, compile=False)
    native_model.to(device)
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_best.input_hook([pil_img])
    native_out = native_model(native_inputs, training=False)

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_best = det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    for key in native_out:
        if hasattr(native_out[key], "shape"):
            assert np.allclose(ops.convert_to_numpy(klygo_raw_dir[key]), ops.convert_to_numpy(native_out[key]), atol=1e-4)
            assert np.allclose(ops.convert_to_numpy(klygo_raw_best[key]), ops.convert_to_numpy(native_out[key]), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    decoded = native_model.decode_predictions(native_out, native_inputs)
    boxes = ops.convert_to_numpy(decoded["boxes"])[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in boxes[:2]:
        x1, y1, x2, y2 = box
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.keras", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "best.keras", "last.keras"],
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

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/report.py`](../../../examples/lifecycle/10-keras-hub-dfine/report.py)

```python
"""Stage 6: Load real KerasHub D-FINE history.csv via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "10-keras-hub-dfine"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="keras", best="val/loss")
    raw_csv = files.load(TRAIN_OUTPUT / "history.csv", verbose=False)

    assert len(raw_csv) == 2, f"Expected 2 history rows, got {len(raw_csv)}"
    assert len(report["history"]["epoch"]) == 2
    assert "val/loss" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="KerasHub D-FINE · Selected Record", show=False)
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
        metrics=("train/loss", "val/loss"),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "keras",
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

- **Source**: [`examples/lifecycle/10-keras-hub-dfine/benchmark.py`](../../../examples/lifecycle/10-keras-hub-dfine/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for DFineDetect."""

import json
import os
import sys

os.environ["KERAS_BACKEND"] = "torch"

import torch

from klygo import files, models

SLUG = "10-keras-hub-dfine"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras-hub/dfine-nano-coco"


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

- **Verified Status**: **PASS (10/10 cases, 5/5 variants)** on Tesla T4 (`cuda:0`, `KERAS_BACKEND=torch`), `weight_delta=483.83`, resume `iterations 2 -> 4`, `fps=4.6`, `latency_avg_ms=217.23`, `PKGS_UNCHANGED=True` (94 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

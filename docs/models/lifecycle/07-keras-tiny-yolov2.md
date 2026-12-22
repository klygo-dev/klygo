# Lifecycle Guide 07: `KerasTinyYOLOV2Detect` (`keras`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `KerasTinyYOLOV2Detect` (`klygo/models/detection/detectors/keras_tiny_yolov2.py`) |
| Representative Model ID | `keras/tiny-yolov2-voc` (1 registered variant) |
| Environment Profile | `keras` (`Python >= 3.11`, `keras>=3.8,<4.0`, `torch>=2.7,<3.0`, `tensorflow`) |
| Report Format | `keras` (`history.csv` via `keras.callbacks.CSVLogger`) |
| Weights Source | Random initialization (no pretrained weights bundled) |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, `KERAS_BACKEND=torch`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `keras` environment under `artifacts/lifecycle/07-keras-tiny-yolov2/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/07-keras-tiny-yolov2/environment.py

# Stages 2-7 (isolated keras environment Python)
ENV_PY=artifacts/lifecycle/07-keras-tiny-yolov2/environments/keras/bin/python
$ENV_PY examples/lifecycle/07-keras-tiny-yolov2/inference.py
$ENV_PY examples/lifecycle/07-keras-tiny-yolov2/train.py
$ENV_PY examples/lifecycle/07-keras-tiny-yolov2/resume.py
$ENV_PY examples/lifecycle/07-keras-tiny-yolov2/reload.py
$ENV_PY examples/lifecycle/07-keras-tiny-yolov2/report.py
$ENV_PY examples/lifecycle/07-keras-tiny-yolov2/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/environment.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'keras' environment for KerasTinyYOLOV2Detect."""

import json
import subprocess

from klygo import environments, files

SLUG = "07-keras-tiny-yolov2"
PROFILE = "keras"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, os, sys; "
        "os.environ['KERAS_BACKEND'] = 'torch'; "
        "import keras, torch, tensorflow, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'keras': keras.__version__, "
        "'keras_backend': keras.backend.backend(), "
        "'torch': torch.__version__, "
        "'tensorflow': tensorflow.__version__, "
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

## Stage 2: Native & Klygo Inference

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/inference.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/inference.py)

```python
"""Stage 2: Native Keras TinyYOLOV2 and Klygo inference verification."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "07-keras-tiny-yolov2"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
MODEL_ID = "keras/tiny-yolov2-voc"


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

    keras.utils.set_random_seed(42)
    detector = models.load(MODEL_ID, device=device, image_size=64)
    detector.warmup()

    # 1. Native Keras forward vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img])
    native_out = ops.convert_to_numpy(detector.model(native_inputs, training=False))

    raw_out = ops.convert_to_numpy(detector.predict(pil_img, mode="raw", threshold=0.0, verbose=False))
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.0, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.0, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.0, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.0, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.0, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.0, verbose=False)

    assert raw_out.shape == native_out.shape
    assert np.allclose(raw_out, native_out, atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert ops.convert_to_numpy(native_mode_out).shape == native_out.shape
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL visualization and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = pil_img.size
    for row in native_out[0][:3]:
        x1, y1, x2, y2 = row[:4]
        draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    result = {
        "model_id": MODEL_ID,
        "device": device,
        "keras_backend": keras.backend.backend(),
        "variants_passed": 1,
        "variants_total": 1,
        "native_shape": list(native_out.shape),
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

## Stage 3: Native Keras Training (Epoch 1)

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/train.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/train.py)

```python
"""Stage 3: Native Keras compile/fit training (epoch 1) for KerasTinyYOLOV2Detect."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files, metrics, models, postprocessing as post

SLUG = "07-keras-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
MODEL_ID = "keras/tiny-yolov2-voc"


@keras.saving.register_keras_serializable(package="klygo_training")
class RegionLoss(keras.losses.Loss):
    """Objectness, cell-center, anchor-size and class loss on raw region logits."""

    def call(self, truth, prediction):
        positive = truth[..., 4]
        count = ops.maximum(ops.sum(positive), 1.0)
        objectness = ops.mean(
            ops.binary_crossentropy(truth[..., 4], prediction[..., 4], from_logits=True)
        )
        centers = ops.sum(
            ops.binary_crossentropy(truth[..., :2], prediction[..., :2], from_logits=True),
            axis=-1,
        )
        sizes = ops.sum(ops.square(truth[..., 2:4] - prediction[..., 2:4]), axis=-1)
        classes = ops.categorical_crossentropy(
            truth[..., 5:], prediction[..., 5:], from_logits=True
        )
        return objectness + ops.sum(positive * (centers + sizes + classes)) / count


def encode(frames, anchors, size, classes):
    grid = size // 32
    pixels, labels = [], []
    resize = keras.layers.Resizing(size, size)
    for frame in frames:
        image = np.asarray(frame.image[..., ::-1], dtype=np.float32)
        pixels.append(ops.convert_to_numpy(resize(image)) / 255.0)
        target = np.zeros((grid, grid, 5, 5 + classes), dtype=np.float32)
        width, height = frame.image_size
        for box, cid in zip(frame.xyxy, frame.class_ids, strict=True):
            x1, y1, x2, y2 = np.asarray(box, dtype=np.float32) / [width, height, width, height] * grid
            center = np.asarray([(x1 + x2) / 2, (y1 + y2) / 2])
            wh = np.asarray([x2 - x1, y2 - y1])
            intersection = np.minimum(anchors, wh).prod(axis=1)
            overlap = intersection / (anchors.prod(axis=1) + wh.prod() - intersection)
            column, row = np.floor(center).astype(int)
            available = [
                anchor
                for anchor in np.argsort(-overlap)
                if target[row, column, anchor, 4] == 0
            ]
            if not available:
                raise ValueError("More objects occupy a cell than available anchors")
            anchor = available[0]
            target[row, column, anchor, :4] = [
                *list(center - [column, row]),
                *list(np.log(wh / anchors[anchor])),
            ]
            target[row, column, anchor, 4] = 1.0
            target[row, column, anchor, 5 + cid] = 1.0
        labels.append(target)
    return (np.stack(pixels), np.stack(labels))


class ValidationCheckpoint(keras.callbacks.Callback):
    def __init__(self, detector, validation, names, output, state):
        super().__init__()
        self.detector = detector
        self.validation = validation
        self.names = names
        self.output = output
        self.state = state

    def on_epoch_end(self, epoch, logs=None):
        predictions = self.validation.copy()
        predictions.repredict(self.detector, threshold=0.001, verbose=False)
        post.compose([post.threshold(0.001), post.nms(0.5), post.clip(), post.top(100)])(predictions)
        values = metrics.map_score(predictions, self.validation)
        score = values["map"]
        if score is None or not np.isfinite(score):
            raise ValueError("Validation requires finite AP and ground truth")
        logs.update({"mAP50-95": score, "mAP50": values["map_50"]})
        improved = self.state["best"] is None or score > self.state["best"]
        self.state.update(epoch=epoch + 1)
        if improved:
            self.state.update(best=score, best_epoch=epoch + 1)
        metadata = {
            "names": self.names,
            "preprocessing": {"image_size": self.state["image_size"]},
        }
        for name in ["last", "best"] if improved else ["last"]:
            temporary = self.output / f"{name}.tmp.keras"
            target = self.output / f"{name}.keras"
            self.detector.model.save(temporary)
            files.move(temporary, target, overwrite=True)
            files.save(str(target) + ".json", metadata, overwrite=True, verbose=False)
        files.save(self.output / "training_state.json", self.state, overwrite=True, verbose=False)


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

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    size, batch, seed = 64, 2, 42
    state = {
        "epoch": 0,
        "best": None,
        "best_epoch": None,
        "dataset_sha256": dataset_hash,
        "image_size": size,
    }
    files.mkdir(TRAIN_OUTPUT)
    keras.utils.set_random_seed(seed)

    detector = models.load(MODEL_ID, weights=None, class_names=names, image_size=size, device=device)
    native = detector.model
    native.to(device)
    before = [ops.convert_to_numpy(w).copy() for w in native.trainable_weights]

    optimizer = keras.optimizers.SGD(learning_rate=0.001, momentum=0.9, clipnorm=10.0)
    loss = RegionLoss()
    native.compile(optimizer=optimizer, loss=loss, jit_compile=False)

    inputs = keras.Input((size, size, 3))
    logits = keras.layers.Reshape((size // 32, size // 32, 5, 5 + len(names)))(native.model(inputs))
    view = keras.Model(inputs, logits)
    view.to(device)
    view.compile(optimizer=optimizer, loss=loss, jit_compile=False)

    anchors = ops.convert_to_numpy(native.anchors)
    train_data = encode(
        datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False),
        anchors,
        size,
        len(names),
    )
    validation = datasets.load(YOLO_DATASET, images_dir="images/val", labels_dir="labels/val", verbose=False)
    validation_data = encode(validation, anchors, size, len(names))

    config = {
        "seed": seed,
        "dataset_sha256": dataset_hash,
        "backend": "torch",
        "epochs": 1,
        "batch": batch,
        "image_size": size,
        "pretrained": None,
        "optimizer": "SGD",
        "lr": 0.001,
        "momentum": 0.9,
    }
    files.save(TRAIN_OUTPUT / "args.yaml", config, overwrite=True, verbose=False)

    callback = ValidationCheckpoint(detector, validation, names, TRAIN_OUTPUT, state)
    view.fit(
        *train_data,
        validation_data=validation_data,
        batch_size=batch,
        epochs=1,
        initial_epoch=0,
        shuffle=False,
        verbose=0,
        callbacks=[
            callback,
            keras.callbacks.CSVLogger(str(TRAIN_OUTPUT / "history.csv"), append=False),
        ],
    )

    after = [ops.convert_to_numpy(w) for w in native.trainable_weights]
    weight_delta = sum(float(np.abs(a - b).sum()) for a, b in zip(after, before))
    assert weight_delta > 0.0, "Model weights did not change during training"
    assert files.is_file(TRAIN_OUTPUT / "last.keras")
    assert files.is_file(TRAIN_OUTPUT / "best.keras")
    assert files.is_file(TRAIN_OUTPUT / "history.csv")
    assert files.is_file(TRAIN_OUTPUT / "training_state.json")

    summary = {
        "device": device,
        "keras_backend": keras.backend.backend(),
        "epoch": state["epoch"],
        "iterations": int(ops.convert_to_numpy(optimizer.iterations)),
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

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/resume.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/resume.py)

```python
"""Stage 4: Fresh-process Keras resume (epoch 1 -> 2) with optimizer state verification."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
import torch

from klygo import datasets, files, metrics, models, postprocessing as post

SLUG = "07-keras-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
MODEL_ID = "keras/tiny-yolov2-voc"


@keras.saving.register_keras_serializable(package="klygo_training")
class RegionLoss(keras.losses.Loss):
    """Objectness, cell-center, anchor-size and class loss on raw region logits."""

    def call(self, truth, prediction):
        positive = truth[..., 4]
        count = ops.maximum(ops.sum(positive), 1.0)
        objectness = ops.mean(
            ops.binary_crossentropy(truth[..., 4], prediction[..., 4], from_logits=True)
        )
        centers = ops.sum(
            ops.binary_crossentropy(truth[..., :2], prediction[..., :2], from_logits=True),
            axis=-1,
        )
        sizes = ops.sum(ops.square(truth[..., 2:4] - prediction[..., 2:4]), axis=-1)
        classes = ops.categorical_crossentropy(
            truth[..., 5:], prediction[..., 5:], from_logits=True
        )
        return objectness + ops.sum(positive * (centers + sizes + classes)) / count


def encode(frames, anchors, size, classes):
    grid = size // 32
    pixels, labels = [], []
    resize = keras.layers.Resizing(size, size)
    for frame in frames:
        image = np.asarray(frame.image[..., ::-1], dtype=np.float32)
        pixels.append(ops.convert_to_numpy(resize(image)) / 255.0)
        target = np.zeros((grid, grid, 5, 5 + classes), dtype=np.float32)
        width, height = frame.image_size
        for box, cid in zip(frame.xyxy, frame.class_ids, strict=True):
            x1, y1, x2, y2 = np.asarray(box, dtype=np.float32) / [width, height, width, height] * grid
            center = np.asarray([(x1 + x2) / 2, (y1 + y2) / 2])
            wh = np.asarray([x2 - x1, y2 - y1])
            intersection = np.minimum(anchors, wh).prod(axis=1)
            overlap = intersection / (anchors.prod(axis=1) + wh.prod() - intersection)
            column, row = np.floor(center).astype(int)
            available = [
                anchor
                for anchor in np.argsort(-overlap)
                if target[row, column, anchor, 4] == 0
            ]
            if not available:
                raise ValueError("More objects occupy a cell than available anchors")
            anchor = available[0]
            target[row, column, anchor, :4] = [
                *list(center - [column, row]),
                *list(np.log(wh / anchors[anchor])),
            ]
            target[row, column, anchor, 4] = 1.0
            target[row, column, anchor, 5 + cid] = 1.0
        labels.append(target)
    return (np.stack(pixels), np.stack(labels))


class ValidationCheckpoint(keras.callbacks.Callback):
    def __init__(self, detector, validation, names, output, state):
        super().__init__()
        self.detector = detector
        self.validation = validation
        self.names = names
        self.output = output
        self.state = state

    def on_epoch_end(self, epoch, logs=None):
        predictions = self.validation.copy()
        predictions.repredict(self.detector, threshold=0.001, verbose=False)
        post.compose([post.threshold(0.001), post.nms(0.5), post.clip(), post.top(100)])(predictions)
        values = metrics.map_score(predictions, self.validation)
        score = values["map"]
        if score is None or not np.isfinite(score):
            raise ValueError("Validation requires finite AP and ground truth")
        logs.update({"mAP50-95": score, "mAP50": values["map_50"]})
        improved = self.state["best"] is None or score > self.state["best"]
        self.state.update(epoch=epoch + 1)
        if improved:
            self.state.update(best=score, best_epoch=epoch + 1)
        metadata = {
            "names": self.names,
            "preprocessing": {"image_size": self.state["image_size"]},
        }
        for name in ["last", "best"] if improved else ["last"]:
            temporary = self.output / f"{name}.tmp.keras"
            target = self.output / f"{name}.keras"
            self.detector.model.save(temporary)
            files.move(temporary, target, overwrite=True)
            files.save(str(target) + ".json", metadata, overwrite=True, verbose=False)
        files.save(self.output / "training_state.json", self.state, overwrite=True, verbose=False)


def main() -> None:
    resume_path = TRAIN_OUTPUT / "last.keras"
    assert files.is_file(resume_path), f"Missing checkpoint: {resume_path}"
    state = files.load(TRAIN_OUTPUT / "training_state.json", verbose=False)

    dataset_hash = {
        str(files.relative(path, YOLO_DATASET)): files.hash(path, algorithm="sha256")
        for path in sorted(files.find(YOLO_DATASET, "*", recursive=True))
        if files.is_file(path) and files.extension(path) != ".cache"
    }
    size = state["image_size"]
    assert state["dataset_sha256"] == dataset_hash, "Dataset fingerprint mismatch on resume"

    raw_names = files.load(YOLO_DATASET / "data.yaml", verbose=False)["names"]
    names = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    keras.utils.set_random_seed(42)

    detector = models.load(MODEL_ID, weights=resume_path, class_names=names, image_size=size, device=device)
    detector.model = keras.saving.load_model(resume_path)
    native = detector.model
    native.to(device)

    optimizer = native.optimizer
    iter_before = int(ops.convert_to_numpy(optimizer.iterations))
    epoch_before = state["epoch"]
    loss = RegionLoss()
    native.compile(optimizer=optimizer, loss=loss, jit_compile=False)

    inputs = keras.Input((size, size, 3))
    logits = keras.layers.Reshape((size // 32, size // 32, 5, 5 + len(names)))(native.model(inputs))
    view = keras.Model(inputs, logits)
    view.to(device)
    view.compile(optimizer=optimizer, loss=loss, jit_compile=False)

    anchors = ops.convert_to_numpy(native.anchors)
    train_data = encode(
        datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False),
        anchors,
        size,
        len(names),
    )
    validation = datasets.load(YOLO_DATASET, images_dir="images/val", labels_dir="labels/val", verbose=False)
    validation_data = encode(validation, anchors, size, len(names))

    callback = ValidationCheckpoint(detector, validation, names, TRAIN_OUTPUT, state)
    view.fit(
        *train_data,
        validation_data=validation_data,
        batch_size=2,
        epochs=2,
        initial_epoch=epoch_before,
        shuffle=False,
        verbose=0,
        callbacks=[
            callback,
            keras.callbacks.CSVLogger(str(TRAIN_OUTPUT / "history.csv"), append=True),
        ],
    )

    iter_after = int(ops.convert_to_numpy(optimizer.iterations))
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

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/reload.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory, best.keras, and last.keras."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "07-keras-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras/tiny-yolov2-voc"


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

    # Native Keras reload parity check
    native_model = keras.saving.load_model(best_path, compile=False)
    native_model.to(device)
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_best.input_hook([pil_img])
    native_out = ops.convert_to_numpy(native_model(native_inputs, training=False))

    klygo_raw_dir = ops.convert_to_numpy(det_dir.predict(pil_img, mode="raw", threshold=0.0, verbose=False))
    klygo_raw_best = ops.convert_to_numpy(det_best.predict(pil_img, mode="raw", threshold=0.0, verbose=False))
    assert np.allclose(klygo_raw_dir, native_out, atol=1e-4)
    assert np.allclose(klygo_raw_best, native_out, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = pil_img.size
    for row in native_out[0][:2]:
        x1, y1, x2, y2 = row[:4]
        draw.rectangle([x1 * w, y1 * h, x2 * w, y2 * h], outline=(0, 255, 255), width=2)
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

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/report.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/report.py)

```python
"""Stage 6: Load real Keras history.csv via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "07-keras-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="keras", best="mAP50-95")
    raw_csv = files.load(TRAIN_OUTPUT / "history.csv", verbose=False)

    assert len(raw_csv) == 2, f"Expected 2 history rows, got {len(raw_csv)}"
    assert len(report["history"]["epoch"]) == 2
    assert "mAP50-95" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="Keras Tiny YOLOv2 · Selected Record", show=False)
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

- **Source**: [`examples/lifecycle/07-keras-tiny-yolov2/benchmark.py`](../../../examples/lifecycle/07-keras-tiny-yolov2/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for KerasTinyYOLOV2Detect."""

import json
import os
import sys

os.environ["KERAS_BACKEND"] = "torch"

import torch

from klygo import files, models

SLUG = "07-keras-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras/tiny-yolov2-voc"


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

- **Verified Status**: **PASS (10/10 cases, 1/1 variant)** on Tesla T4 (`cuda:0`, `KERAS_BACKEND=torch`), `weight_delta=89.94`, resume `iterations 2 -> 4`, `fps=71.6`, `latency_avg_ms=13.96`, `PKGS_UNCHANGED=True` (79 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

# Lifecycle Guide 08: `KerasCVYOLOV8Detect` (`keras-cv`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `KerasCVYOLOV8Detect` (`klygo/models/detection/detectors/keras_cv_yolov8.py`) |
| Representative Model ID | `keras-cv/yolo-v8-m-pascalvoc` (1 registered variant) |
| Environment Profile | `keras-cv` (`Python >= 3.11`, `torch>=2.7,<3.0`, `torchvision>=0.22,<1.0`, `keras>=3.6,<3.9`, `keras-cv>=0.9,<0.10`, `tensorflow`) |
| Report Format | `keras` (`history.csv` via `keras.callbacks.CSVLogger`) |
| Weights Source | KerasCV pretrained Pascal VOC preset (`yolo_v8_m_pascalvoc`) |
| Verified Device | Tesla T4 (`15360 MiB`, CUDA `cuda:0`, `KERAS_BACKEND=torch`, Linux `6.6.159+`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `keras-cv` environment under `artifacts/lifecycle/08-keras-cv-yolov8/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/08-keras-cv-yolov8/environment.py

# Stages 2-7 (isolated keras-cv environment Python)
ENV_PY=artifacts/lifecycle/08-keras-cv-yolov8/environments/keras-cv/bin/python
$ENV_PY examples/lifecycle/08-keras-cv-yolov8/inference.py
$ENV_PY examples/lifecycle/08-keras-cv-yolov8/train.py
$ENV_PY examples/lifecycle/08-keras-cv-yolov8/resume.py
$ENV_PY examples/lifecycle/08-keras-cv-yolov8/reload.py
$ENV_PY examples/lifecycle/08-keras-cv-yolov8/report.py
$ENV_PY examples/lifecycle/08-keras-cv-yolov8/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/environment.py`](../../../examples/lifecycle/08-keras-cv-yolov8/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'keras-cv' environment for KerasCVYOLOV8Detect."""

import json
import subprocess

from klygo import environments, files

SLUG = "08-keras-cv-yolov8"
PROFILE = "keras-cv"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, os, sys; "
        "os.environ['KERAS_BACKEND'] = 'torch'; "
        "import keras, keras_cv, torch, torchvision, tensorflow, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'keras': keras.__version__, "
        "'keras_cv': keras_cv.__version__, "
        "'keras_backend': keras.backend.backend(), "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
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

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/inference.py`](../../../examples/lifecycle/08-keras-cv-yolov8/inference.py)

```python
"""Stage 2: Native KerasCV YOLOv8-M and Klygo inference verification."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "08-keras-cv-yolov8"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
MODEL_ID = "keras-cv/yolo-v8-m-pascalvoc"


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

    detector = models.load(MODEL_ID, device=device)
    detector.warmup()

    # 1. Native KerasCV forward vs Klygo raw/hybrid/native/managed/batch/stream/packed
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

    assert np.allclose(ops.convert_to_numpy(raw_out["boxes"]), ops.convert_to_numpy(native_out["boxes"]), atol=1e-4)
    assert np.allclose(ops.convert_to_numpy(raw_out["classes"]), ops.convert_to_numpy(native_out["classes"]), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert isinstance(native_mode_out, dict) and "boxes" in native_mode_out
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native decoded visualization and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    decoded = detector.model.decode_predictions(native_out, native_inputs)
    boxes = ops.convert_to_numpy(decoded["boxes"])[0]
    confs = ops.convert_to_numpy(decoded["confidence"])[0]
    sx = pil_img.size[0] / detector.image_size[1]
    sy = pil_img.size[1] / detector.image_size[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box, conf in zip(boxes[:3], confs[:3]):
        if conf > 0:
            x1, y1, x2, y2 = box
            draw.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=(255, 215, 0), width=2)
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

## Stage 3: Native KerasCV Training (Epoch 1)

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/train.py`](../../../examples/lifecycle/08-keras-cv-yolov8/train.py)

```python
"""Stage 3: Native KerasCV YOLOV8Detector compile/fit training (epoch 1)."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_cv
import numpy as np
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files, metrics, models, postprocessing as post

SLUG = "08-keras-cv-yolov8"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
MODEL_ID = "keras-cv/yolo-v8-m-pascalvoc"


def batch(frames, size):
    resize = keras.layers.Resizing(size, size)
    pixels, boxes, labels = [], [], []
    count = max(1, max((len(frame) for frame in frames)))
    for frame in frames:
        pixels.append(ops.convert_to_numpy(resize(np.asarray(frame.image[..., ::-1], dtype=np.float32))))
        width, height = frame.image_size
        coordinates = np.full((count, 4), -1.0, dtype=np.float32)
        classes = np.full(count, -1.0, dtype=np.float32)
        if len(frame):
            coordinates[: len(frame)] = np.asarray(frame.xyxy) * ([size / width, size / height] * 2)
            classes[: len(frame)] = frame.class_ids
        boxes.append(coordinates)
        labels.append(classes)
    return (np.stack(pixels), {"boxes": np.stack(boxes), "classes": np.stack(labels)})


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
    size = 64
    state = {
        "epoch": 0,
        "best": None,
        "best_epoch": None,
        "image_size": size,
        "dataset_sha256": dataset_hash,
    }
    files.mkdir(TRAIN_OUTPUT)
    keras.utils.set_random_seed(42)

    backbone = keras_cv.models.YOLOV8Backbone(
        stackwise_channels=[16, 32, 64, 128],
        stackwise_depth=[1, 1, 1, 1],
        include_rescaling=True,
        input_shape=(size, size, 3),
    )
    model = keras_cv.models.YOLOV8Detector(
        backbone=backbone,
        num_classes=len(names),
        bounding_box_format="xyxy",
        fpn_depth=1,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        classification_loss="binary_crossentropy",
        box_loss="ciou",
        jit_compile=False,
    )
    model.save(TRAIN_OUTPUT / "initial.keras")
    before = [ops.convert_to_numpy(w).copy() for w in model.trainable_weights]

    detector = models.load(
        MODEL_ID,
        weights=TRAIN_OUTPUT / "initial.keras",
        class_names=names,
        device=device,
        image_size=[size, size],
    )
    detector.model = model
    model.to(device)

    train_frames = datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False)
    validation = datasets.load(YOLO_DATASET, images_dir="images/val", labels_dir="labels/val", verbose=False)
    callback = ValidationCheckpoint(detector, validation, names, TRAIN_OUTPUT, state)

    model.fit(
        *batch(train_frames, size),
        batch_size=2,
        validation_data=batch(validation, size),
        epochs=1,
        initial_epoch=0,
        verbose=0,
        callbacks=[
            callback,
            keras.callbacks.CSVLogger(str(TRAIN_OUTPUT / "history.csv"), append=False),
        ],
    )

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

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/resume.py`](../../../examples/lifecycle/08-keras-cv-yolov8/resume.py)

```python
"""Stage 4: Fresh-process KerasCV YOLOV8Detector resume (epoch 1 -> 2)."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_cv  # noqa: F401
import numpy as np
import torch

from klygo import datasets, files, metrics, models, postprocessing as post

SLUG = "08-keras-cv-yolov8"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
MODEL_ID = "keras-cv/yolo-v8-m-pascalvoc"


def batch(frames, size):
    resize = keras.layers.Resizing(size, size)
    pixels, boxes, labels = [], [], []
    count = max(1, max((len(frame) for frame in frames)))
    for frame in frames:
        pixels.append(ops.convert_to_numpy(resize(np.asarray(frame.image[..., ::-1], dtype=np.float32))))
        width, height = frame.image_size
        coordinates = np.full((count, 4), -1.0, dtype=np.float32)
        classes = np.full(count, -1.0, dtype=np.float32)
        if len(frame):
            coordinates[: len(frame)] = np.asarray(frame.xyxy) * ([size / width, size / height] * 2)
            classes[: len(frame)] = frame.class_ids
        boxes.append(coordinates)
        labels.append(classes)
    return (np.stack(pixels), {"boxes": np.stack(boxes), "classes": np.stack(labels)})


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

    model = keras.saving.load_model(resume_path, compile=False)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        classification_loss="binary_crossentropy",
        box_loss="ciou",
        jit_compile=False,
    )
    model.optimizer.build(model.trainable_variables)
    model.load_weights(resume_path)
    iter_before = int(ops.convert_to_numpy(model.optimizer.iterations))
    epoch_before = state["epoch"]

    detector = models.load(
        MODEL_ID,
        weights=resume_path,
        class_names=names,
        device=device,
        image_size=[size, size],
    )
    detector.model = model
    model.to(device)

    train_frames = datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False)
    validation = datasets.load(YOLO_DATASET, images_dir="images/val", labels_dir="labels/val", verbose=False)
    callback = ValidationCheckpoint(detector, validation, names, TRAIN_OUTPUT, state)

    model.fit(
        *batch(train_frames, size),
        batch_size=2,
        validation_data=batch(validation, size),
        epochs=2,
        initial_epoch=epoch_before,
        verbose=0,
        callbacks=[
            callback,
            keras.callbacks.CSVLogger(str(TRAIN_OUTPUT / "history.csv"), append=True),
        ],
    )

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

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/reload.py`](../../../examples/lifecycle/08-keras-cv-yolov8/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory, best.keras, and last.keras."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_cv  # noqa: F401
import numpy as np
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "08-keras-cv-yolov8"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras-cv/yolo-v8-m-pascalvoc"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_path = TRAIN_OUTPUT / "best.keras"
    last_path = TRAIN_OUTPUT / "last.keras"
    assert files.is_file(best_path) and files.is_file(last_path)

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device, image_size=[64, 64])
    det_best = models.load(MODEL_ID, weights=best_path, device=device, image_size=[64, 64])
    det_last = models.load(MODEL_ID, weights=last_path, device=device, image_size=[64, 64])

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.keras: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.keras: {det_last.names}"

    # Native KerasCV reload parity check
    native_model = keras.saving.load_model(best_path, compile=False)
    native_model.to(device)
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_best.input_hook([pil_img])
    native_out = native_model(native_inputs, training=False)

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_best = det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    assert np.allclose(ops.convert_to_numpy(klygo_raw_dir["boxes"]), ops.convert_to_numpy(native_out["boxes"]), atol=1e-4)
    assert np.allclose(ops.convert_to_numpy(klygo_raw_best["boxes"]), ops.convert_to_numpy(native_out["boxes"]), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    decoded = native_model.decode_predictions(native_out, native_inputs)
    boxes = ops.convert_to_numpy(decoded["boxes"])[0]
    sx = pil_img.size[0] / 64.0
    sy = pil_img.size[1] / 64.0
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in boxes[:2]:
        x1, y1, x2, y2 = box
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=(0, 255, 255), width=2)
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

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/report.py`](../../../examples/lifecycle/08-keras-cv-yolov8/report.py)

```python
"""Stage 6: Load real KerasCV history.csv via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "08-keras-cv-yolov8"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="keras", best="mAP50-95")
    raw_csv = files.load(TRAIN_OUTPUT / "history.csv", verbose=False)

    assert len(raw_csv) == 2, f"Expected 2 history rows, got {len(raw_csv)}"
    assert len(report["history"]["epoch"]) == 2
    assert "mAP50-95" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="KerasCV YOLOv8 · Selected Record", show=False)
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

- **Source**: [`examples/lifecycle/08-keras-cv-yolov8/benchmark.py`](../../../examples/lifecycle/08-keras-cv-yolov8/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for KerasCVYOLOV8Detect."""

import json
import os
import sys

os.environ["KERAS_BACKEND"] = "torch"

import torch

from klygo import files, models

SLUG = "08-keras-cv-yolov8"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras-cv/yolo-v8-m-pascalvoc"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device, image_size=[64, 64])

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

- **Verified Status**: **PASS (10/10 cases, 1/1 variant)** on Tesla T4 (`cuda:0`, `KERAS_BACKEND=torch`), `weight_delta=1123.09`, resume `iterations 2 -> 4`, `fps=11.0`, `latency_avg_ms=90.93`, `PKGS_UNCHANGED=True` (106 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

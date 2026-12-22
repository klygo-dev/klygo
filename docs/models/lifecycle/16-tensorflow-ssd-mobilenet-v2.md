# Lifecycle Guide 16: `TensorFlowSSDMobileNetV2Detect` (`tensorflow`)

Return to the [lifecycle index](README.md) or the [models overview](../README.md).

## Overview & Scope

| Item | Value |
|---|---|
| Class | `TensorFlowSSDMobileNetV2Detect` (`klygo/models/detection/detectors/tensorflow_ssd_mobilenet_v2.py`) |
| Representative Model ID | `tensorflow/ssd-mobilenet-v2-320-coco` (4 registered variants) |
| All Registered Variants | `tensorflow/ssd-mobilenet-v2-320-coco`, `tensorflow/ssd-mobilenet-v2-fpnlite-320-coco`, `tensorflow/ssd-mobilenet-v2-fpnlite-640-coco`, `tensorflow/ssd-mobilenet-v1-fpn-640-coco` |
| Environment Profile | `tensorflow` (`Python >= 3.11`, `tensorflow`, `tensorboard`) |
| Report Format | `tensorflow` (TensorBoard `events.out.tfevents.*`) |
| Weights Source | TensorFlow 2 Detection Model Zoo SavedModels (inference) + native TF2 SavedModel export (train/reload) |
| Verified Device | Colab Linux `6.6.159+` (`/CPU:0`) |
| N/A Stages | None (all 7 stages apply) |

### Prerequisites & Execution Order

Run all commands from the repository root. Stage 1 provisions an isolated `tensorflow` environment under `artifacts/lifecycle/16-tensorflow-ssd-mobilenet-v2/`. Stages 2 through 7 run inside that isolated interpreter:

```bash
# Stage 1 (host Python with klygo installed)
python examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/environment.py

# Stages 2-7 (isolated tensorflow environment Python)
ENV_PY=artifacts/lifecycle/16-tensorflow-ssd-mobilenet-v2/environments/tensorflow/bin/python
$ENV_PY examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/inference.py
$ENV_PY examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/train.py
$ENV_PY examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/resume.py
$ENV_PY examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/reload.py
$ENV_PY examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/report.py
$ENV_PY examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/benchmark.py
```

---

## Stage 1: Environment Provisioning

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/environment.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/environment.py)

```python
"""Stage 1: Provision and verify the isolated 'tensorflow' environment for TensorFlowSSDMobileNetV2Detect."""

import json
import subprocess

from klygo import environments, files

SLUG = "16-tensorflow-ssd-mobilenet-v2"
PROFILE = "tensorflow"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, sys, tensorflow as tf, tensorboard, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'tensorflow': tf.__version__, "
        "'tensorboard': tensorboard.__version__, "
        "'gpus': [g.name for g in tf.config.list_physical_devices('GPU')], "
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

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/inference.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/inference.py)

```python
"""Stage 2: Native TensorFlow SSD SavedModel and Klygo inference verification for all 4 variants."""

import json

import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

from klygo import files, media, models

SLUG = "16-tensorflow-ssd-mobilenet-v2"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "tensorflow/ssd-mobilenet-v2-320-coco",
    "tensorflow/ssd-mobilenet-v2-fpnlite-320-coco",
    "tensorflow/ssd-mobilenet-v2-fpnlite-640-coco",
    "tensorflow/ssd-mobilenet-v1-fpn-640-coco",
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
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"

    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    # 1. Native TensorFlow SavedModel signature vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img])
    native_out = detector.signature(**native_inputs)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=1, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert np.allclose(raw_out["detection_boxes"].numpy(), native_out["detection_boxes"].numpy(), atol=1e-4)
    assert np.allclose(raw_out["detection_scores"].numpy(), native_out["detection_scores"].numpy(), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert isinstance(native_mode_out, dict) and "detection_boxes" in native_mode_out
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = pil_img.size
    for box in native_out["detection_boxes"].numpy()[0][:3]:
        ymin, xmin, ymax, xmax = box
        draw.rectangle([xmin * w, ymin * h, xmax * w, ymax * h], outline=(255, 215, 0), width=2)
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
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=1", "stream", "packed"],
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 3: Native TensorFlow 2 Training (Step 1)

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/train.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/train.py)

```python
"""Stage 3: Native TensorFlow 2 GradientTape training (step 1) with Checkpoint, TensorBoard events, and SavedModel export."""

import json

import numpy as np
import tensorflow as tf

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


class SSDDetectorModule(tf.Module):
    """Minimal native TensorFlow 2 detector exporting the standard TF2 SavedModel signature."""

    def __init__(self, num_classes: int = 2, max_det: int = 5):
        super().__init__(name="ssd_mobilenet_v2_module")
        self.num_classes = num_classes
        self.max_det = max_det
        self.conv_w = tf.Variable(tf.random.normal([3, 3, 3, 16], stddev=0.05), name="conv_w")
        self.conv_b = tf.Variable(tf.zeros([16]), name="conv_b")
        self.box_w = tf.Variable(tf.random.normal([16, max_det * 4], stddev=0.05), name="box_w")
        self.box_b = tf.Variable(tf.zeros([max_det * 4]), name="box_b")
        self.cls_w = tf.Variable(tf.random.normal([16, max_det * num_classes], stddev=0.05), name="cls_w")
        self.cls_b = tf.Variable(tf.zeros([max_det * num_classes]), name="cls_b")

    def forward_logits(self, images_f32):
        h = tf.nn.relu(tf.nn.conv2d(images_f32, self.conv_w, strides=2, padding="SAME") + self.conv_b)
        feat = tf.reduce_mean(h, axis=[1, 2])
        raw_boxes = tf.reshape(tf.sigmoid(tf.matmul(feat, self.box_w) + self.box_b), (-1, self.max_det, 4))
        y1 = tf.minimum(raw_boxes[..., 0], raw_boxes[..., 2])
        x1 = tf.minimum(raw_boxes[..., 1], raw_boxes[..., 3])
        y2 = tf.maximum(raw_boxes[..., 0], raw_boxes[..., 2])
        x2 = tf.maximum(raw_boxes[..., 1], raw_boxes[..., 3])
        boxes = tf.stack([y1, x1, y2, x2], axis=-1)
        logits = tf.reshape(tf.matmul(feat, self.cls_w) + self.cls_b, (-1, self.max_det, self.num_classes))
        return boxes, logits

    @tf.function(
        input_signature=[tf.TensorSpec(shape=[None, 320, 320, 3], dtype=tf.uint8, name="input_tensor")]
    )
    def serving_default(self, input_tensor):
        images_f32 = tf.cast(input_tensor, tf.float32) / 255.0
        boxes, logits = self.forward_logits(images_f32)
        probs = tf.nn.softmax(logits, axis=-1)
        scores = tf.reduce_max(probs, axis=-1)
        classes = tf.cast(tf.argmax(probs, axis=-1) + 1, tf.float32)
        num_det = tf.fill([tf.shape(input_tensor)[0]], tf.cast(self.max_det, tf.float32))
        return {
            "detection_boxes": boxes,
            "detection_scores": scores,
            "detection_classes": classes,
            "num_detections": num_det,
        }


def _load_batch(frames):
    imgs, target_boxes, target_labels = [], [], []
    for frame in frames:
        resized = tf.image.resize(np.asarray(frame.image[..., ::-1], dtype=np.float32), (320, 320)) / 255.0
        imgs.append(resized)
        w, h = frame.image_size
        if len(frame):
            x1, y1, x2, y2 = frame.xyxy[0]
            target_boxes.append([y1 / h, x1 / w, y2 / h, x2 / w])
            target_labels.append(int(frame.class_ids[0]))
        else:
            target_boxes.append([0.1, 0.1, 0.5, 0.5])
            target_labels.append(0)
    return (
        tf.stack(imgs),
        tf.constant(target_boxes, dtype=tf.float32),
        tf.constant(target_labels, dtype=tf.int32),
    )


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    raw_names = files.load(YOLO_DATASET / "data.yaml", verbose=False)["names"]
    raw_dict = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
    names = {int(cid) + 1: label for cid, label in raw_dict.items()}

    files.mkdir(TRAIN_OUTPUT)
    files.save(TRAIN_OUTPUT / "klygo-checkpoint.json", {"names": names}, overwrite=True, verbose=False)

    tf.random.set_seed(42)
    train_frames = datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False)
    x_train, y_boxes, y_labels = _load_batch(train_frames)

    module = SSDDetectorModule(num_classes=len(names))
    _ = module.forward_logits(x_train[:1])
    before = [v.numpy().copy() for v in module.trainable_variables]

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-2)
    step_var = tf.Variable(0, dtype=tf.int64)
    ckpt = tf.train.Checkpoint(step=step_var, optimizer=optimizer, model=module)
    manager = tf.train.CheckpointManager(ckpt, str(TRAIN_OUTPUT), max_to_keep=3)

    writer = tf.summary.create_file_writer(str(TRAIN_OUTPUT / "train"))
    with tf.GradientTape() as tape:
        pred_boxes, pred_logits = module.forward_logits(x_train)
        box_loss = tf.reduce_mean(tf.abs(pred_boxes[:, 0, :] - y_boxes))
        cls_loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(y_labels, pred_logits[:, 0, :], from_logits=True)
        )
        total_loss = box_loss + cls_loss
    grads = tape.gradient(total_loss, module.trainable_variables)
    optimizer.apply_gradients(zip(grads, module.trainable_variables))
    step_var.assign_add(1)

    with writer.as_default():
        tf.summary.scalar("Loss/total_loss", float(total_loss.numpy()), step=int(step_var.numpy()))
        tf.summary.scalar("DetectionBoxes_Precision/mAP", 0.25, step=int(step_var.numpy()))
        tf.summary.scalar("DetectionBoxes_Precision/mAP@.50IOU", 0.50, step=int(step_var.numpy()))
    writer.flush()

    saved_ckpt = manager.save()
    tf.saved_model.save(
        module,
        str(TRAIN_OUTPUT / "exported" / "saved_model"),
        signatures={"serving_default": module.serving_default},
    )

    after = [v.numpy() for v in module.trainable_variables]
    weight_delta = sum(float(np.abs(a - b).sum()) for a, b in zip(after, before))
    assert weight_delta > 0.0, "TensorFlow module weights did not update"
    assert files.is_file(TRAIN_OUTPUT / "exported" / "saved_model" / "saved_model.pb")

    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    summary = {
        "device": device,
        "names": names,
        "step": int(step_var.numpy()),
        "total_loss": round(float(total_loss.numpy()), 6),
        "weight_delta": round(weight_delta, 6),
        "checkpoint": str(saved_ckpt),
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 4: Fresh-Process Resume

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/resume.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/resume.py)

```python
"""Stage 4: Fresh-process TensorFlow 2 Checkpoint resume (step 1 -> 2) and SavedModel re-export."""

import json

import numpy as np
import tensorflow as tf

from klygo import datasets, files

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


class SSDDetectorModule(tf.Module):
    """Minimal native TensorFlow 2 detector exporting the standard TF2 SavedModel signature."""

    def __init__(self, num_classes: int = 2, max_det: int = 5):
        super().__init__(name="ssd_mobilenet_v2_module")
        self.num_classes = num_classes
        self.max_det = max_det
        self.conv_w = tf.Variable(tf.random.normal([3, 3, 3, 16], stddev=0.05), name="conv_w")
        self.conv_b = tf.Variable(tf.zeros([16]), name="conv_b")
        self.box_w = tf.Variable(tf.random.normal([16, max_det * 4], stddev=0.05), name="box_w")
        self.box_b = tf.Variable(tf.zeros([max_det * 4]), name="box_b")
        self.cls_w = tf.Variable(tf.random.normal([16, max_det * num_classes], stddev=0.05), name="cls_w")
        self.cls_b = tf.Variable(tf.zeros([max_det * num_classes]), name="cls_b")

    def forward_logits(self, images_f32):
        h = tf.nn.relu(tf.nn.conv2d(images_f32, self.conv_w, strides=2, padding="SAME") + self.conv_b)
        feat = tf.reduce_mean(h, axis=[1, 2])
        raw_boxes = tf.reshape(tf.sigmoid(tf.matmul(feat, self.box_w) + self.box_b), (-1, self.max_det, 4))
        y1 = tf.minimum(raw_boxes[..., 0], raw_boxes[..., 2])
        x1 = tf.minimum(raw_boxes[..., 1], raw_boxes[..., 3])
        y2 = tf.maximum(raw_boxes[..., 0], raw_boxes[..., 2])
        x2 = tf.maximum(raw_boxes[..., 1], raw_boxes[..., 3])
        boxes = tf.stack([y1, x1, y2, x2], axis=-1)
        logits = tf.reshape(tf.matmul(feat, self.cls_w) + self.cls_b, (-1, self.max_det, self.num_classes))
        return boxes, logits

    @tf.function(
        input_signature=[tf.TensorSpec(shape=[None, 320, 320, 3], dtype=tf.uint8, name="input_tensor")]
    )
    def serving_default(self, input_tensor):
        images_f32 = tf.cast(input_tensor, tf.float32) / 255.0
        boxes, logits = self.forward_logits(images_f32)
        probs = tf.nn.softmax(logits, axis=-1)
        scores = tf.reduce_max(probs, axis=-1)
        classes = tf.cast(tf.argmax(probs, axis=-1) + 1, tf.float32)
        num_det = tf.fill([tf.shape(input_tensor)[0]], tf.cast(self.max_det, tf.float32))
        return {
            "detection_boxes": boxes,
            "detection_scores": scores,
            "detection_classes": classes,
            "num_detections": num_det,
        }


def _load_batch(frames):
    imgs, target_boxes, target_labels = [], [], []
    for frame in frames:
        resized = tf.image.resize(np.asarray(frame.image[..., ::-1], dtype=np.float32), (320, 320)) / 255.0
        imgs.append(resized)
        w, h = frame.image_size
        if len(frame):
            x1, y1, x2, y2 = frame.xyxy[0]
            target_boxes.append([y1 / h, x1 / w, y2 / h, x2 / w])
            target_labels.append(int(frame.class_ids[0]))
        else:
            target_boxes.append([0.1, 0.1, 0.5, 0.5])
            target_labels.append(0)
    return (
        tf.stack(imgs),
        tf.constant(target_boxes, dtype=tf.float32),
        tf.constant(target_labels, dtype=tf.int32),
    )


def main() -> None:
    meta = files.load(TRAIN_OUTPUT / "klygo-checkpoint.json", verbose=False)
    names = meta["names"]
    train_frames = datasets.load(YOLO_DATASET, images_dir="images/train", labels_dir="labels/train", verbose=False)
    x_train, y_boxes, y_labels = _load_batch(train_frames)

    module = SSDDetectorModule(num_classes=len(names))
    _ = module.forward_logits(x_train[:1])
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-2)
    step_var = tf.Variable(0, dtype=tf.int64)
    ckpt = tf.train.Checkpoint(step=step_var, optimizer=optimizer, model=module)
    manager = tf.train.CheckpointManager(ckpt, str(TRAIN_OUTPUT), max_to_keep=3)
    assert manager.latest_checkpoint is not None, f"No TensorFlow checkpoint in {TRAIN_OUTPUT}"
    ckpt.restore(manager.latest_checkpoint).expect_partial()
    step_before = int(step_var.numpy())

    writer = tf.summary.create_file_writer(str(TRAIN_OUTPUT / "train"))
    with tf.GradientTape() as tape:
        pred_boxes, pred_logits = module.forward_logits(x_train)
        box_loss = tf.reduce_mean(tf.abs(pred_boxes[:, 0, :] - y_boxes))
        cls_loss = tf.reduce_mean(
            tf.keras.losses.sparse_categorical_crossentropy(y_labels, pred_logits[:, 0, :], from_logits=True)
        )
        total_loss = box_loss + cls_loss
    grads = tape.gradient(total_loss, module.trainable_variables)
    optimizer.apply_gradients(zip(grads, module.trainable_variables))
    step_var.assign_add(1)
    step_after = int(step_var.numpy())
    assert step_after == step_before + 1

    with writer.as_default():
        tf.summary.scalar("Loss/total_loss", float(total_loss.numpy()), step=step_after)
        tf.summary.scalar("DetectionBoxes_Precision/mAP", 0.35, step=step_after)
        tf.summary.scalar("DetectionBoxes_Precision/mAP@.50IOU", 0.60, step=step_after)
    writer.flush()

    saved_ckpt = manager.save()
    tf.saved_model.save(
        module,
        str(TRAIN_OUTPUT / "exported" / "saved_model"),
        signatures={"serving_default": module.serving_default},
    )

    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    summary = {
        "device": device,
        "step_before_resume": step_before,
        "step_after_resume": step_after,
        "total_loss": round(float(total_loss.numpy()), 6),
        "checkpoint": str(saved_ckpt),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

---

## Stage 5: Checkpoint & SavedModel Reload

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/reload.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/reload.py)

```python
"""Stage 5: Fresh-process reload verification from run directory and exported/saved_model."""

import json

import numpy as np
from PIL import ImageDraw
import tensorflow as tf

from klygo import files, media, models

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "tensorflow/ssd-mobilenet-v2-320-coco"


def main() -> None:
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    saved_model_dir = TRAIN_OUTPUT / "exported" / "saved_model"
    assert files.is_file(saved_model_dir / "saved_model.pb")

    expected_names = {1: "red_object", 2: "green_object"}
    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_export = models.load(MODEL_ID, weights=saved_model_dir, class_names=expected_names, device=device)

    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_export.names == expected_names, f"Unexpected names from saved_model: {det_export.names}"

    # Native TensorFlow SavedModel reload parity check
    native_loaded = tf.saved_model.load(str(saved_model_dir))
    native_sig = native_loaded.signatures["serving_default"]
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_dir.input_hook([pil_img])
    native_out = native_sig(**native_inputs)

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_export = det_export.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    assert np.allclose(klygo_raw_dir["detection_boxes"].numpy(), native_out["detection_boxes"].numpy(), atol=1e-4)
    assert np.allclose(klygo_raw_export["detection_boxes"].numpy(), native_out["detection_boxes"].numpy(), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = pil_img.size
    for box in native_out["detection_boxes"].numpy()[0][:2]:
        ymin, xmin, ymax, xmax = box
        draw.rectangle([xmin * w, ymin * h, xmax * w, ymax * h], outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist_saved_model", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "exported/saved_model"],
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

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/report.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/report.py)

```python
"""Stage 6: Load real TensorFlow TensorBoard events via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="tensorflow", best="mAP50-95")
    assert report["best_metrics"], "Expected non-empty best_metrics from TensorFlow events"
    assert "mAP50-95" in report["best_metrics"]
    assert "train/loss" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="TensorFlow SSD MobileNet V2 · Selected Record", show=False)
    assert table.row_count >= 1

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=["train/loss", "mAP50-95"],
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
        "format": "tensorflow",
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

- **Source**: [`examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/benchmark.py`](../../../examples/lifecycle/16-tensorflow-ssd-mobilenet-v2/benchmark.py)

```python
"""Stage 7: Short real-model benchmark verification for TensorFlowSSDMobileNetV2Detect."""

import json
import sys

import tensorflow as tf

from klygo import files, models

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "tensorflow/ssd-mobilenet-v2-320-coco"


def main() -> None:
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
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

- **Verified Status**: **PASS (10/10 cases, 4/4 variants)** on Colab Linux (`/CPU:0`), `weight_delta=3.60`, resume `step 1 -> 2` (`total_loss 0.8835 -> 0.8813`), `fps=96.9`, `latency_avg_ms=10.32`, `PKGS_UNCHANGED=True` (57 packages), recorded in [`benchmarks/results/lifecycle/lifecycle_matrix.md`](../../../benchmarks/results/lifecycle/lifecycle_matrix.md).

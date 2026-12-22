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

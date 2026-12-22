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

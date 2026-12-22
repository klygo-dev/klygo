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

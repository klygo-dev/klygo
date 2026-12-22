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

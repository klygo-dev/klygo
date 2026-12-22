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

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

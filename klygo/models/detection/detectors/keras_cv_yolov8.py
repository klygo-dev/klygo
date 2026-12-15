"""KerasCV YOLOv8-M Pascal VOC detector, separate from Ultralytics YOLO."""

from contextlib import nullcontext
from typing import Any

try:
    import keras
    import keras_cv
except ImportError as exc:
    raise ImportError('KerasCV YOLOv8 requires pip install "klygo[keras-cv]".') from exc

from ..base import Detector
from ..functional import source_size
from klygo.utils import checkpoint_metadata, class_names
from .._labels import PASCAL_VOC
from ..hooks import (
    ClassPrompt,
    KerasDetectionOutput,
    KerasImageInput,
)

from .._hooks_inputs import _images, _keras_dtype_policy

__all__ = ["KerasCVYOLOV8Detect"]


class KerasCVYOLOV8Detect(Detector):
    """Load KerasCV's pretrained YOLOV8Detector and resize RGB images to its input.

    Parameters
    ----------
    metadata : dict
        Pascal VOC preset, input image size and optional native device. Resize
        uses stretching; the output hook restores original pixel coordinates.
    **kwargs : object
        Additional Detector initialization options.
    """

    input_format = "rgb"

    _supports_hybrid = True

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)

        self._keras = keras
        options = self.metadata["model"]
        engine = keras.backend.backend()

        if engine not in ("torch", "tensorflow", "jax"):
            raise ValueError(
                "Select KERAS_BACKEND=torch, tensorflow or jax before importing Keras"
            )

        scope = (
            keras.device(str(options["device"]).replace("cuda", "gpu", 1))
            if engine == "tensorflow" and options["device"] is not None
            else nullcontext()
        )
        with scope, _keras_dtype_policy(keras, options.get("dtype")):
            if options.get("weights") is not None and str(options["weights"]).endswith(".keras"):
                self.model = keras.saving.load_model(options["weights"], compile=False)
            else:
                self.model = keras_cv.models.YOLOV8Detector.from_preset(
                    options.get("weights") or self.model_id,
                    bounding_box_format="xyxy",
                    load_weights=options["load_weights"],
                    dtype=options["dtype"],
                )

        if engine == "torch":
            dtype_name = str(options.get("dtype") or "").removeprefix("torch.")
            if dtype_name in ("float16", "bfloat16", "float32", "float64"):
                import torch
                self.model.to(device=options["device"], dtype=getattr(torch, dtype_name))
            else:
                self.model.to(options["device"])

        saved = checkpoint_metadata(options)
        native_names = getattr(self.model, "class_names", None)
        self.names = class_names(
            native_names
            or saved.get(
                "names",
                dict(enumerate(PASCAL_VOC)) if options.get("weights") is None else None,
            )
        )

        self.prompt_hook = ClassPrompt()
        self.output_hook = KerasDetectionOutput()

        self.image_size = options["image_size"]
        self.image_converter = keras.layers.Resizing(*self.image_size, data_format="channels_last")
        self.input_hook = KerasImageInput(processor=self.image_converter)

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run one native batch and decode only for standardized output."""
        images = _images(images)
        kwargs.pop("verbose", None)
        self._class_prompt(prompt)

        decoder = None if native else self.model.prediction_decoder
        previous = None
        if decoder is not None:
            previous = decoder.confidence_threshold, decoder.iou_threshold

        try:
            if decoder is not None:
                decoder.confidence_threshold = float(self.metadata["post"].get("threshold", 0.25))
                decoder.iou_threshold = float(self.metadata["post"].get("iou", 0.5))

            with self.input_hook.inference_context(self.model):
                inputs = self.input_hook(images)
                predictions = self.model(inputs, training=False, **kwargs)

                if native:
                    return self.output_hook(images, predictions, native=True)

                decoded = self.model.decode_predictions(predictions, inputs)
                converter = self.image_converter
                return self.output_hook(
                    images,
                    decoded,
                    names=self.names,
                    metadata=self.metadata["post"],
                    box_format=getattr(
                        self.model,
                        "bounding_box_format",
                        getattr(decoder, "bounding_box_format", "xyxy"),
                    ),
                    image_sizes=[source_size(image) for image in images],
                    image_converter=converter,
                )
        finally:
            if decoder is not None:
                decoder.confidence_threshold, decoder.iou_threshold = previous

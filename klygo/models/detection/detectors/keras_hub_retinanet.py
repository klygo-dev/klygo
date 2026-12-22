"""KerasHub RetinaNet ResNet50-FPN COCO detector."""

from contextlib import nullcontext
from typing import Any

try:
    import keras
    import keras_hub
except ImportError as exc:
    raise ImportError('RetinaNet requires pip install "klygo[keras-hub]".') from exc

from klygo.datasets.labels import COCO_CATEGORY_NAMES
from klygo.utils import checkpoint_metadata, class_names

from ..base import Detector
from ..hooks import (
    ClassPrompt,
    KerasDetectionOutput,
    KerasImageInput,
)

__all__ = ["KerasHubRetinaNetDetect"]


class KerasHubRetinaNetDetect(Detector):
    """Load the real KerasHub RetinaNetObjectDetector COCO preset.

    Parameters
    ----------
    metadata : dict
        Preset ID, optional local preset weights and native device. Model-owned
        preprocessing and box decoding are shared with the D-FINE workflow.
    **kwargs : object
        Additional Detector initialization options.
    """



    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="Keras", **kwargs)

        self._keras = keras
        options = self.metadata["model"]
        engine = keras.backend.backend()
        if engine not in ("torch", "tensorflow", "jax"):
            raise ValueError("Select KERAS_BACKEND=torch, tensorflow or jax before importing Keras")

        scope = (
            keras.device(str(options["device"]).replace("cuda", "gpu", 1))
            if engine == "tensorflow" and options["device"] is not None
            else nullcontext()
        )
        with scope, KerasImageInput.dtype_policy(keras, options.get("dtype")):
            if options.get("weights") is not None and str(options["weights"]).endswith(".keras"):
                self.model = keras.saving.load_model(options["weights"], compile=False)
            else:
                converter = keras_hub.layers.RetinaNetImageConverter.from_preset(
                    options.get("weights") or self.model_id,
                    **self.metadata.get("processor", {}),
                )
                preprocessor = keras_hub.models.RetinaNetObjectDetectorPreprocessor(
                    image_converter=converter
                )
                self.model = keras_hub.models.RetinaNetObjectDetector.from_preset(
                    options.get("weights") or self.model_id,
                    load_weights=options["load_weights"],
                    preprocessor=preprocessor,
                    dtype=options["dtype"],
                )
        if engine == "torch":
            self.model.to(options["device"])

        saved = checkpoint_metadata(options)
        native_names = getattr(self.model, "class_names", None)
        self.names = class_names(
            native_names
            or saved.get(
                "names",
                dict(COCO_CATEGORY_NAMES) if options.get("weights") is None else None,
            )
        )

        self.input_hook = KerasImageInput(processor=self.model.preprocess_samples, unpack=True)
        self.prompt_hook = ClassPrompt()
        self.output_hook = KerasDetectionOutput()
        self._box_format = getattr(
            self.model,
            "bounding_box_format",
            getattr(self.model.prediction_decoder, "bounding_box_format", "xyxy"),
        )
        self._image_converter = self.model.preprocessor.image_converter
        self._decode_graph = None

    def _decode(self, predictions, inputs):
        """Trace the stock TensorFlow decoder without replacing anchor decoding or NMS."""
        decoder = self.model.prediction_decoder
        decode = self.model.decode_predictions
        if (self._keras.backend.backend() != "tensorflow"
                or not type(decoder).__module__.startswith("keras_hub.")
                or type(decoder).__name__ != "NonMaxSuppression"):
            return decode(predictions, inputs)

        # tf.function captures Python attributes. Keep just one configuration,
        # and retrace when the requested thresholds or decoder change.
        key = (id(self.model), id(decoder), decoder.confidence_threshold,
               decoder.iou_threshold, decoder.max_detections, decoder.from_logits,
               decoder.bounding_box_format)
        if self._decode_graph is None or self._decode_graph[0] != key:
            import tensorflow as tf

            self._decode_graph = (key, tf.function(decode, autograph=False))
        return self._decode_graph[1](predictions, inputs)

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run one native batch and decode only for standardized output."""
        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)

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

                decoded = self._decode(predictions, inputs)
                return self.output_hook(
                    images,
                    decoded,
                    names=self.names,
                    metadata=self.metadata["post"],
                    box_format=self._box_format,
                    image_converter=self._image_converter,
                )
        finally:
            if decoder is not None:
                decoder.confidence_threshold, decoder.iou_threshold = previous

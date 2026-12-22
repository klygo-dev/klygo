"""Ultralytics YOLO-World detection wrapper."""

from typing import Any, Dict

try:
    import torch
    from ultralytics import YOLOWorld
    from ultralytics.cfg import DEFAULT_CFG_DICT as _ULTRALYTICS_CFG
except ImportError as exc:
    raise ImportError(
        "YOLO-World requires the Ultralytics model extra. "
        "Install it using 'pip install \"klygo[ultralytics]\"'."
    ) from exc

_ULTRALYTICS_USES_QUANTIZE = "quantize" in _ULTRALYTICS_CFG

from klygo import utils
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import TextPrompt, UltralyticsDetectionOutput


class YOLOWorldDetect(Detector):
    """Run an Ultralytics YOLO-World model with prompt-defined classes."""

    _direct_output_hook = UltralyticsDetectionOutput

    def __init__(self, metadata: Dict[str, Any], **kwargs) -> None:
        super().__init__(metadata=metadata, **kwargs)

        model_options = self.metadata["model"]
        post_config = dict(self.metadata.get("post", {}))

        # 1. Load model once.
        weights = model_options.get("weights")
        self.model = YOLOWorld(weights or self.model_id)

        # 2. Normalize device and dtype once.
        device = model_options.get("device")
        dtype = model_options.get("dtype")
        if device is not None or dtype is not None:
            self.model.to(
                device=device,
                dtype=(
                    getattr(torch, dtype.removeprefix("torch."))
                    if isinstance(dtype, str)
                    else dtype
                ),
            )

        # 3. Cache default vocabulary and fixed prediction options.
        defaults = list(model_options.get("default_classes", self.model.names.values()))
        self._metadata["model"]["default_classes"] = defaults
        self._settings["model"]["default_classes"] = list(defaults)
        self._default_names = dict(enumerate(defaults))
        self.threshold = float(post_config.get("threshold", 0.25))
        self.iou = float(post_config.get("iou", 0.7))
        self._base_post = post_config

        self.predict_options: Dict[str, Any] = {
            **utils.exclude_keys(
                model_options,
                [
                    "weights",
                    "device",
                    "dtype",
                    "device_map",
                    "classes",
                    "default_classes",
                ],
            ),
            **utils.exclude_keys(post_config, ["threshold", "iou", "conf"]),
            "conf": self.threshold,
            "iou": self.iou,
            "verbose": False,
        }
        if "device" not in self.predict_options and device is not None:
            self.predict_options["device"] = device

        dtype_opt = str(dtype or "").lower().replace("torch.", "")
        if dtype_opt == "float16" and "half" not in self.predict_options and "quantize" not in self.predict_options:
            if _ULTRALYTICS_USES_QUANTIZE:
                self.predict_options["quantize"] = 16
            else:
                self.predict_options["half"] = True

        # 4. Initialize hooks once.
        self.prompt_hook = TextPrompt(allow_none=True)
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO-World and delegate output formatting/native passthrough to ``output_hook``."""
        names, classes = self.prompt_hook.prepare(prompt, names=self._default_names)
        if not classes:
            raise ValueError("YOLO-World checkpoint has no default vocabulary; provide a prompt")

        post_config = self.metadata.get("post", {})
        if post_config == self._base_post and not kwargs:
            options = self.predict_options
            threshold = self.threshold
            iou = self.iou
        else:
            options = dict(self.predict_options)
            if post_config != self._base_post:
                threshold = float(post_config.get("threshold", self.threshold))
                iou = float(post_config.get("iou", self.iou))
                options.update(utils.exclude_keys(post_config, ["threshold", "iou", "conf"]))
                options["conf"] = threshold
                options["iou"] = iou
            else:
                threshold = self.threshold
                iou = self.iou
            if kwargs:
                options.update(kwargs)

        if list(self.model.names.values()) != classes:
            self.model.set_classes(classes)

        source = list(images) if isinstance(images, tuple) else images
        predictions = self.model.predict(source=source, **options)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=names,
            metadata={
                "prompt": list(names.values()),
                "threshold": threshold,
                "iou": iou,
            },
        )


__all__ = ["YOLOWorldDetect"]

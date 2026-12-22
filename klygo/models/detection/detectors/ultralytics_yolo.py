"""Ultralytics YOLO detection wrapper."""

from typing import Any, Dict

try:
    import torch
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT as _ULTRALYTICS_CFG

    try:
        from ultralytics import RTDETR
    except ImportError:
        RTDETR = None
except ImportError as exc:
    raise ImportError(
        "YOLO requires the Ultralytics model extra. "
        "Install it using 'pip install \"klygo[ultralytics]\"'."
    ) from exc

_ULTRALYTICS_USES_QUANTIZE = "quantize" in _ULTRALYTICS_CFG

from klygo import utils
from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import ClassPrompt, UltralyticsDetectionOutput


class YOLODetect(Detector):
    """Run a fixed-vocabulary Ultralytics YOLO detector."""

    _direct_output_hook = UltralyticsDetectionOutput

    def __init__(self, metadata: Dict[str, Any], **kwargs) -> None:
        super().__init__(metadata=metadata, **kwargs)

        model_options = self.metadata["model"]
        post_config = dict(self.metadata.get("post", {}))

        # 1. Load model once.
        weights = model_options.get("weights")
        loader = (
            RTDETR
            if RTDETR is not None and str(self.model_id).lower().startswith("rtdetr")
            else YOLO
        )
        self.model = loader(weights or self.model_id)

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

        # 3. Cache fixed configuration and prediction options.
        self.names = dict(self.model.names)
        self.configured_classes = model_options.get("classes")
        self.threshold = float(post_config.get("threshold", 0.25))
        self.iou = float(post_config.get("iou", 0.7))
        self._base_post = post_config

        self.predict_options: Dict[str, Any] = {
            **utils.exclude_keys(
                model_options, ["weights", "device", "dtype", "device_map", "classes"]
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
        self.prompt_hook = ClassPrompt()
        self.output_hook = UltralyticsDetectionOutput()

    def forward(self, images, prompt=None, native: bool = False, **kwargs):
        """Run YOLO and delegate output formatting/native passthrough to ``output_hook``."""
        classes = self.prompt_hook(prompt, names=self.names)
        if classes is None:
            classes = self.configured_classes

        post_config = self.metadata.get("post", {})
        if post_config == self._base_post and not kwargs and classes is None:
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
            if classes is not None:
                options["classes"] = classes

        source = list(images) if isinstance(images, tuple) else images
        predictions = self.model.predict(source=source, **options)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={
                "prompt": prompt,
                "classes": classes,
                "threshold": threshold,
                "iou": iou,
            },
        )


__all__ = ["YOLODetect"]

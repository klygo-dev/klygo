"""SuperGradients YOLO-NAS COCO detection using its native prediction pipeline."""

import warnings
from typing import Any

try:
    import torch
    from super_gradients.training import models as sg_models
except ImportError as exc:
    raise ImportError(
        "YOLO-NAS requires SuperGradients 3.6.1; see docs/models/execution/additional-backends.md for dependency constraints."
    ) from exc

from klygo import utils
from klygo.datasets.labels import COCO
from klygo.utils import checkpoint_metadata, class_names

from ..base import Detector
from ..hooks import ClassPrompt, ImageBatchInput, SuperGradientsDetectionOutput

__all__ = ["SuperGradientsYOLONASDetect"]


class SuperGradientsYOLONASDetect(Detector):
    """Load a real YOLO-NAS variant and retain SuperGradients-owned preprocessing.

    Parameters
    ----------
    metadata : dict
        Architecture ID, checkpoint/pretrained dataset, device and optional native
        dataset processing parameters. Native prediction options live
        in the post group; threshold maps to SuperGradients' conf argument.
    **kwargs : object
        Additional Detector initialization options.
    """




    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="SuperGradients", **kwargs)
        options = self.metadata["model"]
        saved = checkpoint_metadata(options)
        options = {**options, **saved.get("model_config", {})}

        if saved.get("names") is not None and options.get("num_classes") is None:
            options["num_classes"] = max(class_names(saved["names"])) + 1
        if options["weights"] is not None and options.get("num_classes") is None:
            try:
                ckpt = torch.load(str(options["weights"]), map_location="cpu")
            except Exception:
                ckpt = None
            if isinstance(ckpt, dict):
                ckpt_names = (ckpt.get("processing_params") or {}).get("class_names")
                if ckpt_names:
                    options["num_classes"] = len(ckpt_names)

        random_init = options["weights"] is None and options["pretrained_weights"] is None
        if random_init and options.get("num_classes") is None:
            options["num_classes"] = len(COCO)
            warnings.warn(
                f"Initializing '{self.model_id}' with random weights (pretrained_weights=None).",
                UserWarning,
                stacklevel=2,
            )

        self.model = sg_models.get(
            self.model_id,
            checkpoint_path=None if options["weights"] is None else str(options["weights"]),
            pretrained_weights=(
                None if options["weights"] is not None else options["pretrained_weights"]
            ),
            **utils.exclude_keys(
                options,
                [
                    "weights",
                    "model_config",
                    "class_names",
                    "checkpoint_metadata",
                    "processing",
                    "device",
                    "dtype",
                    "device_map",
                    "pretrained_weights",
                ],
            ),
        )

        self.model.to(
            device=options["device"],
            dtype=(
                getattr(torch, options["dtype"].removeprefix("torch."))
                if isinstance(options["dtype"], str)
                else options["dtype"]
            ),
        ).eval()

        processing = options.get("processing") or saved.get("preprocessing")
        if processing is None and random_init:
            from super_gradients.training.processing.processing import (
                default_yolo_nas_coco_processing_params,
            )

            processing = default_yolo_nas_coco_processing_params()
        if processing is not None:
            self.model.set_dataset_processing_params(**processing)

        names = self.model._class_names or saved.get("names")
        if names is None and random_init:
            names = list(COCO)
        if names is None:
            raise ValueError("SuperGradients model must expose native class names")

        self.names = class_names(names)

        dtype_opt = str(options.get("dtype") or "").lower().replace("torch.", "")
        if dtype_opt == "float16" and "fp16" not in self._metadata.get("post", {}):
            self._metadata.setdefault("post", {})["fp16"] = True
            self._settings.setdefault("post", {})["fp16"] = True

        self.input_hook = ImageBatchInput()
        self.prompt_hook = ClassPrompt()
        self.output_hook = SuperGradientsDetectionOutput()

        post_config = dict(self.metadata["post"])
        self._base_post = post_config
        self.threshold = post_config.get("threshold", 0.25)
        self.predict_options: dict[str, Any] = {
            **{k: v for k, v in post_config.items() if k != "threshold"},
            "conf": self.threshold,
        }
        dtype_opt = str(self.metadata["model"].get("dtype") or "").lower().replace("torch.", "")
        if "fp16" not in self.predict_options and dtype_opt == "float16":
            self.predict_options["fp16"] = True

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Return native ImagesDetectionPrediction or converted Detection frames."""
        images = self.input_hook(images)
        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)

        post_config = self.metadata["post"]
        if post_config == self._base_post and not kwargs:
            options = self.predict_options
        else:
            options = dict(self.predict_options)
            if post_config != self._base_post:
                post = dict(post_config)
                threshold = post.pop("threshold", self.threshold)
                options.update(post)
                options["conf"] = threshold
            if kwargs:
                options.update(kwargs)

        predictions = self.model.predict(images, **options)
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata={"prompt": prompt, **post_config},
        )

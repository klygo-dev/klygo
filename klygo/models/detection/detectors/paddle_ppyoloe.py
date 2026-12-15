"""PaddleDetection PP-YOLOE+ CSPResNet-S COCO model."""

from contextlib import nullcontext
from typing import Any

try:
    import paddle
    from ppdet import model_zoo
    from ppdet.core.workspace import create, load_config
    from ppdet.data.reader import BatchCompose, Compose
    from ppdet.utils.checkpoint import load_weight
except ImportError as exc:
    raise ImportError("PP-YOLOE requires PaddlePaddle and PaddleDetection 2.8.") from exc

from .._labels import COCO
from ..base import Detector
from klygo.utils import checkpoint_metadata, class_names
from ..hooks import (
    ClassPrompt,
    ConcatenatedDetectionOutput,
    PaddleDetectionInput,
)

from .._hooks_inputs import _images

__all__ = ["PaddlePPYOLOEDetect"]


class PaddlePPYOLOEDetect(Detector):
    """Build the real PP-YOLOE+ model and its configured COCO test transforms.

    Parameters
    ----------
    metadata : dict
        Official PaddleDetection model-zoo ID, optional checkpoint and device.
        Defaults select PP-YOLOE+ CSPResNet-S trained for 80 epochs on COCO.
    **kwargs : object
        Additional Detector initialization options.
    """

    input_format = "rgb"

    _supports_hybrid = True

    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="PaddleDetection", **kwargs)

        options = self.metadata["model"]
        if options["device"] is not None:
            paddle.set_device(str(options["device"]).replace("cuda", "gpu", 1))

        saved = checkpoint_metadata(options)
        architecture = saved.get("model_config")

        if options["weights"] is not None and architecture is None:
            raise ValueError(
                "Custom PaddleDetection weights require the training YAML in model_config"
            )

        config = load_config(
            architecture if architecture is not None else model_zoo.get_config_file(self.model_id)
        )

        if options["weights"] is not None:
            self.names = class_names(saved.get("names"))
            if config["num_classes"] != max(self.names) + 1:
                raise ValueError("PaddleDetection config num_classes and class IDs disagree")
            self.model = create(config["architecture"])
            load_weight(self.model, str(options["weights"]))
        else:
            self.model = model_zoo.get_model(self.model_id, pretrained=options["load_weights"])
            self.names = dict(enumerate(COCO))

        dtype_opt = str(options.get("dtype") or "").lower()
        if dtype_opt == "float16":
            self.model.eval()
        else:
            self.model.to(dtype=options["dtype"]).eval()

        reader = config["TestReader"]
        # Inputs are decoded RGB already; the hook supplies Decode's metadata.
        sample_transforms = [
            {name: params or {} for name, params in step.items() if name != "Decode"}
            for step in reader["sample_transforms"]
        ]
        sample_pipeline = Compose(
            [step for step in sample_transforms if step], num_classes=len(self.names)
        )
        batch_pipeline = BatchCompose(
            reader.get("batch_transforms", []),
            num_classes=len(self.names),
            collate_batch=reader.get("collate_batch", True),
        )

        self.input_hook = PaddleDetectionInput(
            sample_pipeline=sample_pipeline,
            batch_pipeline=batch_pipeline,
        )
        self.prompt_hook = ClassPrompt()
        self.output_hook = ConcatenatedDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Call the Paddle Layer and pass its original bbox dictionary to the hook."""

        images = _images(images)
        kwargs.pop("verbose", None)
        self._class_prompt(prompt)
        inputs = self.input_hook(images, model=self.model)

        dtype_opt = str(self.metadata["model"].get("dtype") or "").lower()
        amp_ctx = (
            paddle.amp.auto_cast(enable=True, dtype="float16", level="O1")
            if dtype_opt == "float16"
            else nullcontext()
        )
        with paddle.no_grad(), amp_ctx:
            predictions = self.model(inputs, **kwargs)

        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata=self.metadata["post"],
        )

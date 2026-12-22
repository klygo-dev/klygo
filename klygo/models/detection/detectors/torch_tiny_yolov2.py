"""Tiny YOLOv2 VOC architecture implemented exclusively with torch.nn."""

from typing import Any

import numpy as np

try:
    import torch
    from torch import nn
    from torchvision.transforms import v2 as transforms
except (ImportError, RuntimeError) as exc:
    raise ImportError('Tiny YOLOv2 requires pip install "klygo[torch]".') from exc

from klygo.datasets.labels import PASCAL_VOC
from klygo.utils import checkpoint_metadata, class_names

from ..base import Detector
from ..hooks import (
    ClassPrompt,
    DenseDetectionOutput,
    TorchImageInput,
)

__all__ = ["TinyYOLOV2", "TorchTinyYOLOV2Detect"]


class TinyYOLOV2(nn.Module):
    """Explicit nine-convolution VOC model with native dense box decoding."""

    def __init__(self, anchors, num_classes=20):
        super().__init__()

        anchors = torch.as_tensor(anchors, dtype=torch.float32)
        if anchors.shape != (5, 2) or not torch.isfinite(anchors).all() or (anchors <= 0).any():
            raise ValueError("Expected five finite positive anchor pairs")

        self.num_classes = num_classes
        self.register_buffer("anchors", anchors)

        self.model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(16, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(128, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2, stride=2),
            nn.Conv2d(256, 512, 3, padding=1, bias=False),
            nn.BatchNorm2d(512, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.ConstantPad2d((0, 1, 0, 1), -float("inf")),
            nn.MaxPool2d(2, stride=1),
            nn.Conv2d(512, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(1024, 1024, 3, padding=1, bias=False),
            nn.BatchNorm2d(1024, eps=1e-5, momentum=0.1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(1024, 5 * (5 + num_classes), 1),
        )

    def forward(self, inputs):
        logits = self.model(inputs).permute(0, 2, 3, 1)

        batch, height, width, _ = logits.shape
        x = logits.reshape(batch, height, width, 5, 5 + self.num_classes)
        if self.training:
            return x

        # Grid
        cells = torch.ones_like(x[..., 0, 0])
        grid_x = cells.cumsum(dim=2) - 1
        grid_y = cells.cumsum(dim=1) - 1

        # Box centers
        centers = torch.stack(
            [
                (x[..., 0].sigmoid() + grid_x[..., None]) / width,
                (x[..., 1].sigmoid() + grid_y[..., None]) / height,
            ],
            dim=-1,
        )

        # Box sizes
        sizes = x[..., 2:4].clamp(-20, 20).exp() * self.anchors
        sizes = torch.stack(
            [
                sizes[..., 0] / width,
                sizes[..., 1] / height,
            ],
            dim=-1,
        )

        # Bounding boxes (xyxy)
        boxes = torch.cat(
            [
                centers - sizes / 2,
                centers + sizes / 2,
            ],
            dim=-1,
        )

        # Class scores
        scores = x[..., 4:5].sigmoid() * x[..., 5:].softmax(dim=-1)

        return torch.cat([boxes, scores], dim=-1).reshape(
            batch,
            height * width * 5,
            4 + self.num_classes,
        )


class _TinyTorchImageInput(TorchImageInput):
    """Batch the built-in RGB resize without changing torchvision's CPU rounding."""

    def __init__(self, size):
        self._pipeline = transforms.Compose([
            transforms.ToImage(),
            transforms.Resize((size, size), antialias=False),
            transforms.ToDtype(torch.float32, scale=True),
        ])
        super().__init__(processor=self._pipeline)

    def _stack(self, images, device):
        if self.processor is not self._pipeline or not all(
            isinstance(x, np.ndarray) and x.dtype == np.uint8 and x.shape == images[0].shape
            for x in images
        ):
            return super()._stack(images, device)

        # Keep the channels-last strides during resize. Transfer bytes, then
        # apply the original float32 scaling before the model dtype conversion.
        _, resize, scale = self._pipeline.transforms
        batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
        return scale(resize(batch).to(device)).contiguous()


class TorchTinyYOLOV2Detect(Detector):
    """Build native Tiny YOLOv2; optional checkpoints carry state_dict and names.

    No pretrained download is implied. Without weights, parameters are randomly
    initialized. Native returns dense normalized xyxy boxes and class scores.
    """



    def __init__(self, metadata: dict[str, Any], **kwargs):
        super().__init__(metadata=metadata, backend="PyTorch", **kwargs)

        options = self.metadata["model"]
        checkpoint = None
        if options["weights"] is not None:
            checkpoint = torch.load(options["weights"], map_location="cpu", weights_only=True)
        saved = checkpoint_metadata(options, checkpoint)
        size = options["image_size"]
        if size is None:
            size = saved.get("preprocessing", {}).get("image_size", 416)

        if isinstance(size, bool) or not isinstance(size, int) or size < 32 or size % 32:
            raise ValueError("image_size must be a positive multiple of 32")

        self.names = class_names(saved.get("names", PASCAL_VOC if checkpoint is None else None))

        architecture = {"anchors": options["anchors"], "num_classes": max(self.names) + 1}
        architecture.update(saved.get("model_config", {}))
        architecture["num_classes"] = saved.get("num_classes", architecture["num_classes"])
        if architecture["num_classes"] != max(self.names) + 1:
            raise ValueError("Checkpoint head size and class IDs disagree")

        self.model = TinyYOLOV2(**architecture)
        if checkpoint is not None:
            self.model.load_state_dict(checkpoint.get("state_dict", checkpoint))

        self.model.to(
            device=options["device"],
            dtype=(
                getattr(torch, options["dtype"].removeprefix("torch."))
                if isinstance(options["dtype"], str)
                else options["dtype"]
            ),
        ).eval()

        self.input_hook = _TinyTorchImageInput(size)
        self.prompt_hook = ClassPrompt()
        self.output_hook = DenseDetectionOutput()

    def forward(self, images, prompt=None, native=False, **kwargs):
        """Run the raw nn.Module, then convert its output without postprocessing."""
        kwargs.pop("verbose", None)
        self.prompt_hook(prompt, names=self.names)

        inputs = self.input_hook(images, model=self.model)

        with self.input_hook.inference_context():
            predictions = self.model(inputs, **kwargs)

        post = self.metadata["post"]
        return self.output_hook(
            images,
            predictions,
            native=native,
            names=self.names,
            metadata=post,
        )

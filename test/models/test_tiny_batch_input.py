"""Parity checks for the Tiny YOLOv2 batch input path."""
import importlib.util
import unittest

import numpy as np
from PIL import Image


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("torchvision"),
    "Requires Torch and torchvision",
)
class TestTinyBatchInput(unittest.TestCase):
    def test_matches_per_image_pipeline(self):
        import torch
        from klygo.models.detection._hooks_inputs import _images
        from klygo.models.detection.detectors.torch_tiny_yolov2 import _TinyTorchImageInput

        rng = np.random.default_rng(42)
        x = rng.integers(0, 256, size=(4, 33, 47, 3), dtype=np.uint8)
        original = x.copy()
        hook = _TinyTorchImageInput(32)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            model = torch.nn.Linear(1, 1).to(device)
            for batch in (x, x[:1], x[:, :, ::-1], x[:, :, :, :1],
                          x.astype(np.float32) / 255, [x[0], x[1, :15]],
                          [Image.fromarray(x[0]), Image.fromarray(x[1])]):
                with self.subTest(device=device, shape=batch[0].size):
                    expected = torch.stack([hook.processor(im) for im in _images(batch)])
                    actual = hook(batch, model=model)
                    self.assertTrue(actual.is_contiguous())
                    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        np.testing.assert_array_equal(original, x)

    def test_custom_processor_is_respected(self):
        import torch
        from klygo.models.detection.detectors.torch_tiny_yolov2 import _TinyTorchImageInput

        hook = _TinyTorchImageInput(32)
        hook.processor = lambda image: torch.full((3, 2, 2), 0.5)
        batch = hook(np.zeros((2, 8, 8, 3), dtype=np.uint8), model=torch.nn.Linear(1, 1))
        torch.testing.assert_close(batch, torch.full((2, 3, 2, 2), 0.5))

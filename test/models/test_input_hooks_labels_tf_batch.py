"""Unit tests for ImageBatchInput, public datasets.labels, and TF dynamic batch."""

from __future__ import annotations

import importlib
import unittest

import numpy as np
from PIL import Image

from klygo.datasets import labels
from klygo.datasets.labels import (
    COCO,
    COCO_CATEGORY_IDS,
    COCO_CATEGORY_NAMES,
    PASCAL_VOC,
)
from klygo.models.detection._hooks_inputs import _images
from klygo.models.detection._inference import UnsupportedInference
from klygo.models.detection.hooks import ImageBatchInput, TFDetectionInput


class TestImageBatchInput(unittest.TestCase):
    def test_valid_inputs_match_images_helper(self):
        hook = ImageBatchInput()
        pil_rgb = Image.new("RGB", (32, 24), (10, 20, 30))
        pil_rgba = Image.new("RGBA", (32, 24), (10, 20, 30, 255))
        arr_rgb = np.zeros((24, 32, 3), dtype=np.uint8)
        arr_4d = np.zeros((2, 24, 32, 3), dtype=np.uint8)

        for sample in (pil_rgb, pil_rgba, [pil_rgb, arr_rgb], arr_4d):
            actual = hook(sample)
            expected = _images(sample)
            self.assertEqual(len(actual), len(expected))
            for a, e in zip(actual, expected, strict=True):
                self.assertEqual(type(a), type(e))
                np.testing.assert_array_equal(np.asarray(a), np.asarray(e))

    def test_invalid_inputs_rejected(self):
        hook = ImageBatchInput()
        with self.assertRaises(TypeError):
            hook([])
        with self.assertRaises(TypeError):
            hook("not_an_image.jpg")
        with self.assertRaises(TypeError):
            hook(np.zeros((16, 16, 3), dtype=np.int32))
        with self.assertRaises(ValueError):
            hook(np.zeros((16, 16, 2), dtype=np.uint8))


class TestPublicDatasetLabels(unittest.TestCase):
    def test_public_exports_and_mappings(self):
        self.assertIs(labels.COCO, COCO)
        self.assertIs(labels.PASCAL_VOC, PASCAL_VOC)
        self.assertIs(labels.COCO_CATEGORY_IDS, COCO_CATEGORY_IDS)
        self.assertIs(labels.COCO_CATEGORY_NAMES, COCO_CATEGORY_NAMES)

        self.assertIsInstance(labels.COCO, tuple)
        self.assertIsInstance(labels.PASCAL_VOC, tuple)
        self.assertIsInstance(labels.COCO_CATEGORY_IDS, tuple)
        self.assertIsInstance(labels.COCO_CATEGORY_NAMES, dict)

        self.assertEqual(len(labels.COCO), 80)
        self.assertEqual(len(labels.PASCAL_VOC), 20)
        self.assertEqual(len(labels.COCO_CATEGORY_IDS), 80)
        self.assertEqual(len(labels.COCO_CATEGORY_NAMES), 80)
        self.assertEqual(
            labels.COCO_CATEGORY_NAMES,
            dict(zip(labels.COCO_CATEGORY_IDS, labels.COCO, strict=True)),
        )
        # Non-contiguous COCO category IDs must remain distinct from 0..79 indices
        self.assertEqual(labels.COCO_CATEGORY_NAMES[1], "person")
        self.assertNotIn(12, labels.COCO_CATEGORY_NAMES)
        self.assertEqual(labels.COCO_CATEGORY_NAMES[90], "toothbrush")

    def test_old_private_labels_module_removed(self):
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("klygo.models.detection._labels")


class TestTFDynamicBatchSignature(unittest.TestCase):
    def test_fixed_uint8_and_dynamic_float32_signatures(self):
        try:
            import tensorflow as tf
        except ImportError:
            self.skipTest("TensorFlow not installed")

        img = Image.new("RGB", (32, 24), (120, 180, 240))

        # Fixed batch=1 uint8 signature
        fixed_spec = tf.TensorSpec(shape=(1, None, None, 3), dtype=tf.uint8)
        fixed_hook = TFDetectionInput(spec=fixed_spec, input_name="input_tensor")
        out1 = fixed_hook([img])
        self.assertEqual(out1["input_tensor"].dtype, tf.uint8)
        self.assertEqual(tuple(out1["input_tensor"].shape), (1, 24, 32, 3))
        with self.assertRaises(UnsupportedInference):
            fixed_hook([img, img])

        # Dynamic batch=None float32 signature
        dyn_spec = tf.TensorSpec(shape=(None, None, None, 3), dtype=tf.float32)
        dyn_hook = TFDetectionInput(spec=dyn_spec, input_name="input_tensor")
        for b in (1, 2, 4):
            out = dyn_hook([img] * b)
            t = out["input_tensor"]
            self.assertEqual(t.dtype, tf.float32)
            self.assertEqual(tuple(t.shape), (b, 24, 32, 3))
            # Pixel range preserved (not divided by 255)
            self.assertAlmostEqual(float(t[0, 0, 0, 0].numpy()), 120.0)


if __name__ == "__main__":
    unittest.main()

"""Regression tests for Hooks Helpers Refactor (Supplement)."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from klygo.models.detection.base import Detector
from klygo.models.detection.hooks import (
    ClassPrompt,
    DenseDetectionOutput,
    HuggingFaceTensorInput,
    KerasDetectionOutput,
    KerasImageInput,
    LocateAnythingDetectionOutput,
    TFDetectionOutput,
    TextPrompt,
)


class TestHooksHelpersRefactor(unittest.TestCase):
    def test_keras_dtype_policy_restores_on_success_and_exception(self):
        state = {"policy": "float32"}

        class FakeMixedPrecision:
            @staticmethod
            def global_policy():
                return state["policy"]

            @staticmethod
            def set_global_policy(p):
                state["policy"] = p

        fake_keras = SimpleNamespace(mixed_precision=FakeMixedPrecision)

        with KerasImageInput.dtype_policy(fake_keras, None):
            self.assertEqual(state["policy"], "float32")

        with KerasImageInput.dtype_policy(fake_keras, "mixed_float16"):
            self.assertEqual(state["policy"], "mixed_float16")
        self.assertEqual(state["policy"], "float32")

        with self.assertRaises(RuntimeError):
            with KerasImageInput.dtype_policy(fake_keras, "float16"):
                self.assertEqual(state["policy"], "float16")
                raise RuntimeError("init failed")
        self.assertEqual(state["policy"], "float32")

    def test_output_hooks_auto_derive_image_sizes_for_nonsquare_and_single_images(self):
        im1 = Image.new("RGB", (200, 100))
        im2 = Image.new("RGB", (80, 160))

        # TFDetectionOutput with single image (not wrapped in list) and no image_sizes arg
        tf_hook = TFDetectionOutput(label_offset=-1, normalized=True)
        tf_pred = {
            "detection_boxes": np.array([[[0.1, 0.2, 0.5, 0.8]]], dtype=np.float32),
            "detection_scores": np.array([[0.9]], dtype=np.float32),
            "detection_classes": np.array([[1]], dtype=np.int32),
            "num_detections": np.array([1], dtype=np.int64),
        }
        tf_out = tf_hook(im1, tf_pred, names={0: "person"})
        self.assertEqual(len(tf_out), 1)
        self.assertEqual(tf_out[0].image_size, (200, 100))
        np.testing.assert_allclose(tf_out[0].boxes[0], [40.0, 10.0, 160.0, 50.0])

        # KerasDetectionOutput with mixed non-square images and no image_sizes arg
        k_hook = KerasDetectionOutput(box_format="xyxy", normalized=True)
        k_pred = {
            "boxes": np.array([[[0.0, 0.0, 0.5, 1.0]], [[0.25, 0.5, 0.75, 1.0]]], dtype=np.float32),
            "confidence": np.array([[0.8], [0.7]], dtype=np.float32),
            "classes": np.array([[0], [0]], dtype=np.int32),
            "num_detections": np.array([1, 1], dtype=np.int64),
        }
        k_out = k_hook([im1, im2], k_pred, names={0: "car"})
        self.assertEqual(len(k_out), 2)
        np.testing.assert_allclose(k_out[0].boxes[0], [0.0, 0.0, 100.0, 100.0])
        np.testing.assert_allclose(k_out[1].boxes[0], [20.0, 80.0, 60.0, 160.0])

        # LocateAnythingDetectionOutput without image_sizes arg
        la_hook = LocateAnythingDetectionOutput()
        la_out = la_hook([im1], [["<box><100><200><500><800></box>"]], names={0: "dog"})
        self.assertEqual(len(la_out), 1)
        self.assertEqual(la_out[0].image_size, (200, 100))
        np.testing.assert_allclose(la_out[0].boxes[0], [20.0, 20.0, 100.0, 80.0])

        # DenseDetectionOutput with single image
        dense_hook = DenseDetectionOutput(normalized=True)
        dense_pred = np.array([[[0.1, 0.2, 0.6, 0.8, 0.95]]], dtype=np.float32)
        d_out = dense_hook(im1, dense_pred, names={0: "obj"})
        self.assertEqual(len(d_out), 1)
        np.testing.assert_allclose(d_out[0].boxes[0], [20.0, 20.0, 120.0, 80.0])

        # BaseOutputHook image_sizes (W, H) and target_sizes (H, W) helpers
        self.assertEqual(dense_hook.image_sizes([im1, im2]), [(200, 100), (80, 160)])
        self.assertEqual(dense_hook.target_sizes([im1, im2]), [(100, 200), (160, 80)])

    def test_hf_prepare_images_and_prompt_hooks_replace_base_helpers(self):
        hf_hook = HuggingFaceTensorInput()
        im = Image.new("RGB", (32, 24))
        prepared = hf_hook.prepare_images(im)
        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared[0].size, (32, 24))

        cp = ClassPrompt()
        self.assertIsNone(cp(None, names={0: "person"}))
        self.assertEqual(cp("person", names={0: "person", 1: "car"}), [0])
        with self.assertRaises(ValueError):
            cp("unknown", names={0: "person"})

        tp = TextPrompt(allow_none=True)
        self.assertEqual(
            tp.prepare(None, names={0: "cat", 1: "dog"}), ({0: "cat", 1: "dog"}, ["cat", "dog"])
        )
        self.assertEqual(
            tp.prepare("car, bus", names={0: "cat"}), ({0: "car", 1: "bus"}, ["car", "bus"])
        )

        self.assertFalse(hasattr(Detector, "_class_prompt"))
        self.assertFalse(hasattr(Detector, "_text_vocabulary"))


if __name__ == "__main__":
    unittest.main()

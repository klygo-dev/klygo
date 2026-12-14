"""Tests for environment-aware model loading (Part A)."""

import os
import unittest
import warnings
from unittest import mock

import torch.nn as nn

from klygo import models
from klygo.models._environment import resolve_environment_profile


class _TinyDetector(nn.Module):
    def forward(self, x):
        return x


class TestEnvironmentAwareModelLoading(unittest.TestCase):
    def test_paddle_gpu_distribution_satisfies_native_runtime_requirement(self):
        from types import SimpleNamespace
        from klygo.models._environment import _validate_profile_dependencies

        spec = {"dependencies": ["paddlepaddle>=3.0,<4"]}
        env = SimpleNamespace(name="paddle", python="python")
        with mock.patch("klygo.models._environment.get_profile", return_value=spec):
            _validate_profile_dependencies(
                "paddle", env, versions={"paddlepaddle-gpu": "3.3.0"},
            )
            with self.assertRaisesRegex(RuntimeError, "requires >=3.0,<4"):
                _validate_profile_dependencies(
                    "paddle", env, versions={"paddlepaddle-gpu": "2.6.2"},
                )

    def test_profile_resolution_covers_all_centralized_profiles(self):
        cases = [
            ({"model_id": "yolov8n.pt", "details": {"library": "ultralytics"}}, "ultralytics"),
            ({"model_id": "torch-tiny-yolov2-voc", "details": {"library": "torch"}}, "torch"),
            ({"model_id": "fasterrcnn_mobilenet_v3_large_fpn", "details": {"library": "torchvision"}}, "torchvision"),
            ({"model_id": "grounding-dino-tiny", "details": {"library": "transformers"}}, "transformers"),
            ({"model_id": "florence-2-base", "details": {"library": "transformers"}}, "florence2"),
            ({"model_id": "locate-anything", "details": {"library": "transformers"}}, "locate-anything"),
            ({"model_id": "keras-tiny-yolov2-voc", "details": {"library": "keras"}}, "keras"),
            ({"model_id": "dfine_nano_coco", "details": {"library": "keras-hub"}}, "keras-hub"),
            ({"model_id": "yolo_v8_m_pascalvoc", "details": {"library": "keras-cv"}}, "keras-cv"),
            ({"model_id": "rf-detr-nano", "details": {"library": "rfdetr"}}, "rfdetr"),
            ({"model_id": "tf-ssd-mobilenet-v2-320-coco", "details": {"library": "tensorflow"}}, "tensorflow"),
            ({"model_id": "paddle-ppyoloe-plus-s-coco", "details": {"library": "paddle"}}, "paddle"),
            ({"model_id": "detectron2-faster-rcnn-r50-fpn", "details": {"library": "detectron2"}}, "detectron2"),
            ({"model_id": "mmdet-rtmdet-tiny", "details": {"library": "mmdet"}}, "mmdet"),
            ({"model_id": "yolo-nas-s", "details": {"library": "super-gradients"}}, "super-gradients"),
        ]
        for entry, expected in cases:
            self.assertEqual(resolve_environment_profile(entry), expected)

        self.assertIsNone(resolve_environment_profile({"model_id": "custom-unprofiled"}))

    def test_load_custom_module_records_current_env_metadata(self):
        os.environ["KLYGO_TEST_SECRET_TOKEN"] = "super-secret"
        try:
            loaded = models.load(_TinyDetector())
            self.assertIsNotNone(loaded.env)
            self.assertIn("name", loaded.env)
            self.assertIn("type", loaded.env)
            self.assertIn("python", loaded.env)
            self.assertIn("python_version", loaded.env)
            self.assertIn("backend", loaded.env)
            self.assertNotIn("selection", loaded.env)
            self.assertNotIn("variables", loaded.env)
            self.assertNotIn("KLYGO_TEST_SECRET_TOKEN", repr(loaded.env))
        finally:
            os.environ.pop("KLYGO_TEST_SECRET_TOKEN", None)

    def test_rejects_env_argument(self):
        for env_arg in (None, "local", "other-venv"):
            with self.subTest(env=env_arg):
                with self.assertRaises(TypeError) as ctx:
                    models.load(_TinyDetector(), env=env_arg)
                self.assertIn("env is no longer supported", str(ctx.exception))

    def test_rejects_missing_profile_dependency_without_silent_install(self):
        custom_entry = {
            "class": "klygo.models.detection.Detector",
            "model_id": "mmdet-rtmdet-tiny",
            "details": {"backend": "MMDetection", "library": "mmdet"},
            "flags": {"model": False, "post": True},
        }
        with mock.patch("importlib.metadata.version", side_effect=ImportError):
            with mock.patch("klygo.models._environment.importlib.metadata.version", side_effect=__import__("importlib.metadata").metadata.PackageNotFoundError):
                with mock.patch("importlib.util.find_spec", return_value=None):
                    with self.assertRaises(RuntimeError) as ctx:
                        models.load(custom_entry)
        self.assertIn("mmdet", str(ctx.exception))

    def test_model_status_flags_and_deprecation_warning(self):
        deprecated_entry = {
            "class": "klygo.models.detection.Detector",
            "model_id": "custom-deprecated",
            "environment_profile": None,
            "status": "deprecated",
            "replacement": "ultralytics/yolo11s",
            "details": {"backend": "Custom"},
            "flags": {"model": False, "post": True},
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            dep_model = models.load(deprecated_entry)
        self.assertEqual(dep_model.status, "deprecated")
        self.assertEqual(dep_model.replacement, "ultralytics/yolo11s")
        self.assertTrue(
            any(issubclass(w.category, DeprecationWarning) and "ultralytics/yolo11s" in str(w.message) for w in caught)
        )

        legacy_entry = {
            "class": "klygo.models.detection.Detector",
            "model_id": "custom-legacy",
            "environment_profile": None,
            "status": "legacy",
            "details": {"backend": "Custom"},
            "flags": {"model": False, "post": True},
        }
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            leg_model = models.load(legacy_entry)
        self.assertEqual(leg_model.status, "legacy")
        self.assertFalse(any(issubclass(w.category, DeprecationWarning) for w in caught))


if __name__ == "__main__":
    unittest.main()

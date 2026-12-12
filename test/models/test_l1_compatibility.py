"""Acceptance tests for Level 1 (compatibility) benchmark refactor."""

from itertools import product
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import files, models
from klygo.models.detection import results as outputs
from test.models import test_benchmark as fixtures

orchestrator = fixtures.orchestrator


class ModelStreamDetector(models.Detector):
    """Test detector declaring backend streaming capability."""

    _supports_backend_stream = True

    def __init__(self, *, empty_boxes=False, fail_stream=False):
        super().__init__(
            metadata={
                "model_id": "model-stream-fixture",
                "flags": {"model": False, "post": True},
                "model": {"fixture": None},
                "post": {"threshold": 0.25},
                "priority": {"post": ["threshold"]},
            },
            backend="Custom",
        )
        self.empty_boxes = empty_boxes
        self.fail_stream = fail_stream
        self.stream_closed = False
        self.stream_consumed = 0
        self.calls = []

    def forward(self, images, prompt=None, native=False, **kwargs):
        model_stream = kwargs.get("stream", False)
        self.calls.append((images, native, model_stream))
        if native and model_stream:
            detector = self

            def gen():
                try:
                    detector.stream_consumed += 1
                    yield {"batch": 0}
                    if detector.fail_stream:
                        raise RuntimeError("backend stream failed")
                    detector.stream_consumed += 1
                    yield {"batch": 1}
                finally:
                    detector.stream_closed = True

            return gen()

        if self.empty_boxes:
            records = [
                {"boxes": [], "scores": [], "labels": [], "class_ids": []}
                for _ in images
            ]
        else:
            records = [
                {
                    "boxes": [[1, 2, 4, 5]],
                    "scores": [0.9],
                    "labels": ["object"],
                    "class_ids": [0],
                }
                for _ in images
            ]
        return records if native else outputs.build_detections(images, records)


class TestL1Compatibility(unittest.TestCase):
    setUp = fixtures.TestBenchmark.setUp

    def test_msp_candidates_have_explicit_axes_and_statuses(self):
        for stream, packed in product((False, True), repeat=2):
            report = self.model.benchmark(
                self.images, video_source=self.video, preset="compatibility",
                modules=["modes"], stream=stream, packed=packed, verbose=False,
            )
            self.assertTrue(report["passed"], report["cases"])
            cases = report["cases"]
            self.assertEqual(len(cases), 4 * (2 if stream else 1) * (2 if packed else 1))
            self.assertEqual(len({case["id"] for case in cases}), len(cases))
            self.assertEqual({case["mode"] for case in cases}, {"managed", "native", "hybrid", "raw"})
            self.assertEqual({case["stream"] for case in cases}, {False, stream})
            self.assertEqual({case["packed"] for case in cases}, {False, packed})
            self.assertEqual(report["coverage"]["modes"]["hybrid"]["UNSUPPORTED"],
                             (2 if stream else 1) * (2 if packed else 1))
            self.assertTrue(all(case.get("reason") for case in cases if case["status"] == "UNSUPPORTED"))

    def test_mode_selection_deduplicates_and_validates_reader_controls(self):
        report = self.model.benchmark(
            self.images, video_source=self.video, preset="compatibility",
            modules=["modes", "state"], mode=["raw", "raw", "native"],
            stream=False, packed=False, verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        by_id = {case["id"]: case for case in report["cases"]}
        self.assertEqual(by_id["modes/raw/s0p0"]["status"], "PASS")
        self.assertEqual(by_id["modes/native/s0p0"]["status"], "PASS")
        self.assertEqual(by_id["state/raw_reader_options"]["status"], "EXPECTED_ERROR")
        self.assertEqual(report["manifest"]["compatibility_flags"]["mode"], ["raw", "native"])

    def test_disabled_features_never_run_in_unrelated_modules(self):
        report = self.model.benchmark(
            self.images, video_source=self.video, preset="compatibility",
            mode="managed", stream=False, packed=False, verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        by_id = {case["id"]: case for case in report["cases"]}
        for key in ("sources/lazy_stream", "outputs/video_32", "outputs/packed_parity",
                    "cleanup/early_stream_close"):
            self.assertEqual(by_id[key]["status"], "SKIP", key)
            self.assertTrue(by_id[key]["disabled"])

    def test_backend_stream_closes_and_unexpected_errors_fail(self):
        for fail in (False, True):
            detector = ModelStreamDetector(fail_stream=fail)
            report = detector.benchmark(
                self.images, video_source=self.video, preset="compatibility",
                modules=["modes"], mode="raw", verbose=False,
            )
            by_id = {case["id"]: case for case in report["cases"]}
            self.assertEqual(by_id["modes/raw/s0p0"]["status"], "PASS")
            self.assertEqual(by_id["modes/raw/s1p0"]["status"], "FAIL" if fail else "PASS")
            self.assertTrue(detector.stream_closed)

    def test_empty_valid_detections_pass_in_managed_mode(self):
        det = ModelStreamDetector(empty_boxes=True)
        report = det.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["outputs"],
            stream=False,
            packed=False,
            verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        by_id = {c["id"]: c for c in report["cases"]}
        self.assertEqual(by_id["outputs/images_16"]["status"], "PASS")
        self.assertEqual(by_id["outputs/images_16"]["details"]["objects"], 0)

    def test_reject_invalid_msp_options_before_loading(self):
        for key, value in (("mode", []), ("mode", ["managed", "unknown"]), ("mode", None),
                           ("stream", [True]), ("packed", 1)):
            with self.subTest(key=key, value=value), patch.object(orchestrator, "_isolated") as run:
                for fn, call in ((self.model.benchmark, {}), (models.benchmark, {"model_ids": "candidate"})):
                    with self.assertRaises((TypeError, ValueError)):
                        fn(source=self.images, video_source=self.video, preset="compatibility",
                           verbose=False, **call, **{key: value})
                run.assert_not_called()

    def test_msp_expands_runtime_and_seed_axes(self):
        with patch.object(orchestrator, "_isolated", return_value={"status": "PASS"}) as run:
            report = models.benchmark(
                "candidate", source=self.images, video_source=self.video, preset="compatibility",
                device=["cpu", "cuda:0"], seed=[7, 13], mode="managed", verbose=False,
            )
        self.assertEqual(run.call_count, 4)
        self.assertEqual({case["seed"] for case in report["cases"]}, {7, 13})

    def test_mapping_device_map_accepted_and_masks_device_in_l1(self):
        with patch.object(
            orchestrator, "_isolated", return_value={"status": "PASS"}
        ) as run:
            report = models.benchmark(
                "candidate",
                source=self.images,
                video_source=self.video,
                preset="compatibility",
                device="cuda:0",
                dtype="float16",
                device_map={"": 0},
                verbose=False,
            )
        self.assertTrue(report["passed"])
        self.assertEqual(run.call_count, 1)
        runtime = report["cases"][0]["runtime"]
        self.assertIsNone(runtime["device"])
        self.assertEqual(runtime["dtype"], "float16")
        self.assertEqual(runtime["device_map"], {"": 0})

    def test_manifest_rejects_changed_flags_and_resumes_matching_run(self):
        with tempfile.TemporaryDirectory() as root:
            save = files.path(root) / "l1"
            first = self.model.benchmark(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["modes"],
                mode=["raw", "native"],
                stream=False,
                packed=True,
                save=save,
                verbose=False,
            )
            self.assertEqual(
                first["manifest"]["compatibility_flags"],
                {"mode": ["raw", "native"], "stream": False, "packed": True},
            )
            calls = self.model.calls
            resumed = self.model.benchmark(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["modes"],
                mode=["raw", "native"],
                stream=False,
                packed=True,
                save=save,
                resume=True,
                verbose=False,
            )
            self.assertEqual(calls, self.model.calls)
            self.assertEqual(resumed["coverage"], first["coverage"])
            with self.assertRaisesRegex(ValueError, "manifest"):
                self.model.benchmark(
                    self.images,
                    video_source=self.video,
                    preset="compatibility",
                    modules=["modes"],
                    mode="raw",
                    stream=False,
                    packed=True,
                    save=save,
                    resume=True,
                    verbose=False,
                )
            checkpoint = files.load(save / "checkpoint.json", verbose=False)
            checkpoint["manifest"]["compatibility_contract"] = "l1-rnsp-v2"
            files.save(save / "checkpoint.json", checkpoint, overwrite=True, verbose=False)
            with self.assertRaisesRegex(ValueError, "manifest.*MSP"):
                self.model.benchmark(preset="compatibility", save=save, resume=True, verbose=False)

    def test_yolo_world_default_vocabulary_avoids_repeated_set_classes_in_l1(self):
        from klygo.models.detection.hooks import TextPrompt

        class FakeYOLOWorldBackend:
            def __init__(self):
                self.names = {0: "person", 1: "car", 2: "dog"}
                self.set_classes_calls = []

            def set_classes(self, classes):
                self.set_classes_calls.append(list(classes))
                self.names = {i: c for i, c in enumerate(classes)}

        class FakeYOLOWorldDetect(models.Detector):
            def __init__(self):
                super().__init__(
                    metadata={
                        "model_id": "fake-yolo-world",
                        "flags": {"model": False, "post": True},
                        "model": {"default_classes": ["person", "car", "dog"]},
                        "post": {"threshold": 0.25},
                        "priority": {"post": ["threshold"]},
                    },
                    backend="Ultralytics",
                )
                self.model = FakeYOLOWorldBackend()
                self.prompt_hook = TextPrompt(allow_none=True)

            def forward(self, images, prompt=None, native=False, **kwargs):
                names, classes = self.prompt_hook.prepare(
                    prompt, names=dict(enumerate(self.metadata["model"]["default_classes"]))
                )
                if list(self.model.names.values()) != classes:
                    self.model.set_classes(classes)
                records = [
                    {"boxes": [[1, 2, 4, 5]], "scores": [0.9], "labels": [names[0]], "class_ids": [0]}
                    for _ in images
                ]
                return records if native else outputs.build_detections(images, records, names=names)

        det = FakeYOLOWorldDetect()
        report = det.benchmark(
            self.images,
            video_source=self.video,
            preset="compatibility",
            modules=["modes", "outputs", "prompts"],
            verbose=False,
        )
        self.assertTrue(report["passed"], report["cases"])
        # set_classes is only exercised in prompts/* (not repeated on every modes/outputs case)
        self.assertLessEqual(len(det.model.set_classes_calls), 8)

    def test_device_map_auto_evaluates_actual_placement_when_hf_device_map_absent(self):
        import torch

        class FakeMappedDetector(models.Detector):
            _supports_device_map = True

            def __init__(self, metadata=None, **kwargs):
                super().__init__(
                    metadata=metadata
                    or {
                        "model_id": "fake-florence-mapped",
                        "flags": {"model": False, "post": True},
                        "model": {"device_map": None, "device": "cpu"},
                        "post": {},
                    },
                    backend="Hugging Face",
                )
                self.model = torch.nn.Linear(2, 2)

            def forward(self, images, prompt=None, native=False, **kwargs):
                records = [
                    {"boxes": [[1, 2, 4, 5]], "scores": [0.9], "labels": ["object"], "class_ids": [0]}
                    for _ in images
                ]
                return records if native else outputs.build_detections(images, records)

        det = FakeMappedDetector()
        with patch("klygo.models.load", return_value=FakeMappedDetector()):
            report = det.benchmark(
                self.images,
                video_source=self.video,
                preset="compatibility",
                modules=["device_map"],
                verbose=False,
            )
        self.assertTrue(report["passed"], report["cases"])
        dm_case = report["cases"][0]
        self.assertEqual(dm_case["id"], "device_map/auto")
        self.assertEqual(dm_case["status"], "PASS")
        self.assertEqual(dm_case["details"]["actual_devices"], ["cpu"])
        self.assertIsNone(dm_case["details"]["hf_device_map"])


if __name__ == "__main__":
    unittest.main()

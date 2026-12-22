"""Native custom inference, session ownership and removed legacy module checks."""

import importlib
import subprocess
import sys
import unittest

from PIL import Image

from klygo import models
from klygo.models.detection.hooks import ClassPrompt, DetectionOutput


class SessionDetector(models.Detector):
    def __init__(self, fail=False):
        super().__init__(backend="Custom", model_id="session-test")
        self.events = []
        self.fail = fail

    def forward(self, images, prompt=None, native=False):
        self.events.append("infer")
        if self.fail:
            raise ValueError("inference failed")
        return [{"boxes": []} for _ in images]


class FixedVocabularyDetector(models.Detector):
    def __init__(self):
        super().__init__(backend="Custom", model_id="fixed-vocabulary")
        self.names = {0: "person", 2: "car"}
        self.prompt_hook = ClassPrompt()
        self.output_hook = DetectionOutput()

    def forward(self, images, prompt=None, native=False):
        self.prompt_hook(prompt, names=self.names)
        self.last_output = [
            {"boxes": [[1, 1, 4, 4]], "scores": [0.9], "labels": [0]}
            for _ in images
        ]
        return self.output_hook(
            images, self.last_output, native=native, names=self.names,
        )


class TestPredictionSession(unittest.TestCase):
    def test_native_avoids_managed_snapshots_and_keeps_tail(self):
        from unittest.mock import patch
        for stream in (True, False):
            detector = SessionDetector()
            with patch.object(detector, "_config_snapshot", side_effect=AssertionError("snapshot")):
                rows = list(detector.predict(self.images[:1] * 37, native=True,
                                             batch=16, stream=stream, verbose=False))
            self.assertEqual(len(rows), 37)
            self.assertEqual(detector.events, ["infer"] * 3)

    def test_nested_metadata_isolated_across_frames_and_sessions(self):
        from unittest.mock import patch
        detector = SessionDetector()
        snapshot = {"nested": [{"names": ["cat"]}]}
        with patch.object(detector, "_config_snapshot", return_value=snapshot):
            for stream in (True, False):
                a, b, c = detector.predict(self.images, batch=2, stream=stream, verbose=False)
                a.metadata["predict_config"]["nested"][0]["names"].append("dog")
                for frame in (b, c):
                    self.assertEqual(frame.metadata["predict_config"], {"nested": [{"names": ["cat"]}]})
                self.assertEqual(snapshot["nested"][0]["names"], ["cat"])

    def test_stream_video_pixels_survive_prefetch_and_close(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import cv2
        import numpy as np
        from klygo.media._lazy_media import VideoReader

        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "clip.mp4")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10, (32, 24))
            if not writer.isOpened():
                self.skipTest("MP4 encoder unavailable")
            try:
                for i in range(7):
                    writer.write(np.full((24, 32, 3), (i*25, 50, 200), np.uint8))
            finally:
                writer.release()
            for batch in (1, 3):
                stream = SessionDetector().predict(path, batch=batch, workers=2, prefetch=2,
                                                   verbose=False, stream=True)
                frames = list(stream)
                self.assertEqual(len(frames), 7)
                with patch.object(VideoReader, "read_frame", side_effect=AssertionError("redecode")):
                    for i, frame in enumerate(frames):
                        self.assertEqual(frame.frame_index, i)
                        np.testing.assert_allclose(frame.image[0, 0], [i*25, 50, 200], atol=6)
                    np.testing.assert_array_equal(frames[0].plot(), frames[0].image)

    def test_generated_labels_are_local_to_each_prediction(self):
        class Generated(SessionDetector):
            def _session_prompt(self, prompt):
                return {2: "person", 9: "car"}

            def forward(self, images, prompt=None, native=False):
                return [{"boxes": [[1, 1, 4, 4]] * len(labels), "labels": labels,
                         "class_ids": [dict(car=9, cat=1, dog=3)[s] for s in labels]}
                        for labels in (next(self.labels) for _ in images)]

        detector = Generated()
        for stream in (False, True):
            for batch in (1, 2, 3):
                detector.labels = iter([["car", "cat", "car"], [], ["cat", "dog"]])
                frames = list(detector.predict(self.images, stream=stream, batch=batch, verbose=False))
                self.assertEqual([list(f.class_ids) for f in frames], [[9, 10, 9], [], [10, 11]])
                detector.labels = iter([["dog"]])
                frame, = detector.predict(self.images[:1], stream=stream, verbose=False)
                self.assertEqual(list(frame.class_ids), [10])
                self.assertEqual(frames[-1].names, {10: "cat", 11: "dog"})

    def setUp(self):
        self.images = [Image.new("RGB", (12, 8)) for _ in range(3)]

    def test_prompt_ids_names_switch_clear_and_native_identity(self):
        detector = FixedVocabularyDetector()
        result = detector.predict(self.images, prompt=2, verbose=False)
        self.assertEqual(detector.names, {0: "person", 2: "car"})
        self.assertEqual(detector.predict_config["prompt"], [2])
        # A backend may return another known class; conversion must preserve its label and ID.
        self.assertEqual(result[0].names, {0: "person"})
        detector.predict(self.images, prompt=" PERSON . ", verbose=False)
        self.assertEqual(detector.names, {0: "person", 2: "car"})
        detector.predict(self.images, prompt=None, verbose=False)
        self.assertEqual(detector.names, {0: "person", 2: "car"})
        raw = detector.predict(self.images, prompt=2, native=True, batch=3, verbose=False)
        self.assertEqual(raw, detector.last_output)
        for item, expected in zip(raw, detector.last_output):
            self.assertIs(item, expected)
        self.assertEqual(detector.names, {0: "person", 2: "car"})
        with self.assertRaises(ValueError):
            detector.predict(self.images, prompt="unknown", verbose=False)
        self.assertEqual(detector.names, {0: "person", 2: "car"})

    def test_stream_keeps_its_prompt_and_restores_current_names(self):
        detector = FixedVocabularyDetector()
        stream = detector.predict(self.images, prompt=2, stream=True, verbose=False)
        frames = list(stream)
        detector.predict(self.images[0], prompt="person", verbose=False)
        self.assertEqual([frame.metadata["prompt"] for frame in frames], [[2]] * 3)
        self.assertEqual(detector.names, {0: "person", 2: "car"})
        self.assertEqual({0: "person", 2: "car"}, {0: "person", 2: "car"})

    def test_forward_once_per_batch(self):
        detector = SessionDetector()
        result = detector.predict(self.images, workers=0, verbose=False)
        self.assertEqual(len(result), 3)
        self.assertEqual(detector.events, ["infer"] * 3)

    def test_in_memory_native_prediction_calls_forward_once(self):
        detector = SessionDetector()
        result = detector.predict(self.images, native=True, batch=3, verbose=False)
        self.assertEqual(len(result), 3)
        self.assertIsInstance(result, list)
        self.assertEqual(result, [{"boxes": []}, {"boxes": []}, {"boxes": []}])
        self.assertEqual(detector.events, ["infer"])

    def test_lazy_stream_stops_early(self):
        detector = SessionDetector()
        result = detector.predict(self.images, stream=True, workers=0, verbose=False)
        self.assertEqual(detector.events, [])
        iterator = iter(result)
        next(iterator)
        result.close()
        self.assertEqual(detector.events, ["infer"])

    def test_forward_error_propagates(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                detector = SessionDetector(fail=True)
                with self.assertRaisesRegex(ValueError, "inference failed"):
                    result = detector.predict(self.images, stream=stream, workers=0, verbose=False)
                    if stream:
                        list(result)
                self.assertEqual(detector.events, ["infer"])

    def test_forward_only_custom_model_needs_no_execution_adapter(self):
        class Custom(models.Detector):
            def forward(self, images, prompt=None):
                return [{"boxes": []} for _ in images]

        detector = Custom(backend="Custom")
        self.assertEqual(len(detector.predict(self.images, verbose=False)), 3)

    def test_removed_legacy_packages_are_not_importable(self):
        for mod in (
            "klygo.models.backend",
            "klygo.models._compat",
            "klygo.models._frameworks",
            "klygo.models.runtime",
        ):
            with self.subTest(mod=mod):
                with self.assertRaises(ModuleNotFoundError):
                    importlib.import_module(mod)

    def test_detection_helpers_import_does_not_load_frameworks(self):
        code = '''
import sys
from klygo.models.detection import hooks, functional
assert not {"torch", "keras", "tensorflow", "jax", "ultralytics", "transformers"}.intersection(sys.modules)
from klygo import models
from klygo.models.detection.hooks import ClassPrompt, DetectionOutput
from PIL import Image
class Custom(models.Detector):
    def forward(self, images, prompt=None):
        return [{"boxes": []} for _ in images]
assert len(Custom().predict(Image.new("RGB", (8, 8)), verbose=False)) == 1
'''
        completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)


if __name__ == "__main__":
    unittest.main()

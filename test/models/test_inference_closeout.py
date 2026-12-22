"""Source lifetime and direct inference regression checks."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from klygo import media
from klygo.models.detection.hooks import UltralyticsDetectionOutput
from test.models.test_prediction_session import SessionDetector


class Echo(SessionDetector):
    _direct_output_hook = UltralyticsDetectionOutput

    def __init__(self):
        super().__init__()
        self.output_hook = UltralyticsDetectionOutput()
        self.names = {0: "car", 1: "person"}

    def forward(self, images, prompt=None, native=False):
        self.events.append(len(images))
        if native:
            return images
        rows = [np.array([[0, 0, 3, 3, .9, 1]], np.float32)
                if image[0, 0, 0] else np.empty((0, 6), np.float32) for image in images]
        return self.output_hook(images, [
            SimpleNamespace(names=self.names, boxes=SimpleNamespace(data=r)) for r in rows
        ], names=self.names)


class CloseoutTests(unittest.TestCase):
    def setUp(self):
        self.images = [np.full((16, 20, 3), i * 25, np.uint8) for i in range(5)]

    def test_plain_native_freezes_sequence_and_shares_pixels(self):
        model = Echo()
        items = list(self.images)
        with patch.object(media, "load", side_effect=AssertionError("unexpected decoder")):
            stream = model.predict(items, native=True, stream=True, batch=2,
                                   prefetch=2, workers=4, verbose=False)
            items.clear()
            output = list(stream)
        self.assertEqual(model.events, [2, 2, 1])
        for actual, image in zip(output, self.images, strict=True):
            self.assertTrue(np.shares_memory(actual, image))
            np.testing.assert_array_equal(actual, image)
        self.assertIsNone(model._active_stream)

    def test_managed_empty_and_nonempty_keep_independent_state(self):
        model = Echo()
        with patch.object(model, "_pack_detection", side_effect=AssertionError("second bind")):
            output = list(model.predict(self.images, stream=True, batch=2,
                                        workers=4, prefetch=2, verbose=False))
        self.assertEqual([f.frame_index for f in output], list(range(5)))
        self.assertEqual([len(f) for f in output], [0, 1, 1, 1, 1])
        self.assertEqual(len({f.identity for f in output}), 5)
        self.assertEqual(output[0].boxes.shape, (0, 6))
        self.assertEqual(output[1].labels, ["person"])
        output[1].metadata["speed"]["fps"] = -1
        self.assertGreater(output[2].metadata["speed"]["fps"], 0)
        for f, a in zip(output, self.images, strict=True):
            np.testing.assert_array_equal(f.image, a)

    def test_slicing_and_noncontiguous_inputs_retain_generic_processing(self):
        model = Echo()
        with patch.object(media, "load", wraps=media.load) as load:
            output = model.predict(self.images, native=True, sample_rate=2, verbose=False)
            self.assertEqual([int(a[0, 0, 0]) for a in output], [0, 50, 100])
            model.predict([self.images[0][:, ::-1]], native=True, verbose=False)
            self.assertEqual(load.call_count, 2)
        with self.assertRaises(ValueError):
            model.predict([np.empty((0, 1, 3), np.uint8)], native=True, verbose=False)

    def test_video_identity_pixels_and_path_after_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "clip.avi"
            media.save_video(video, self.images, fourcc="MJPG", fps=5)
            model = Echo()
            out = list(model.predict(video, stream=True, batch=2, prefetch=2, verbose=False))
            self.assertEqual([f.frame_index for f in out], list(range(5)))
            self.assertEqual({f.source_id for f in out}, {video.resolve().as_posix()})
            self.assertEqual({f.source_path for f in out}, {str(video.resolve())})
            self.assertGreater(int(out[-1].image[0, 0, 0]), 90)
            self.assertLess(int(out[0].image[0, 0, 0]), 10)

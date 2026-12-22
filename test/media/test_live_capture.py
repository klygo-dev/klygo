"""Exercise capture inputs without cameras, network access, or hardware codecs."""

import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from klygo import media, models, preprocessing


class CaptureDetector(models.Detector):
    def forward(self, images, prompt=None, native=False, **kwargs):
        if native:
            return images
        return [{"boxes": [], "scores": []} for _ in images]


class TestLiveCapture(unittest.TestCase):
    def capture(self, count=5, *, opened=True):
        capture = Mock()
        capture.isOpened.return_value = opened
        capture.get.return_value = 0
        capture.read.side_effect = [
            (True, np.full((6, 8, 3), index, dtype=np.uint8)) for index in range(count)
        ] + [(False, None)]
        return capture

    def test_camera_sampling_is_sequential_and_frames_survive_close(self):
        capture = self.capture()
        with patch("cv2.VideoCapture", return_value=capture) as open_capture:
            with media.load(0, stream=True, sample_rate=2, max_frames=2) as stream:
                self.assertIsNone(stream.total_frames)
                frames = list(stream)
                self.assertEqual((stream.width, stream.height), (8, 6))
            self.assertEqual([frame.frame_index for frame in frames], [0, 2])
            self.assertIsNone(frames[0].path)
            frames[1].unload()
            self.assertEqual(frames[1].to_pil().getpixel((0, 0)), (2, 2, 2))
            self.assertEqual(frames[1].lazy_crop((0, 0, 4, 3)).to_pil().size, (4, 3))
        open_capture.assert_called_once_with(0)
        self.assertEqual(capture.read.call_count, 3)
        capture.set.assert_not_called()
        capture.release.assert_called_once()

    def test_protocols_and_pipeline_pass_through(self):
        for source in (
            "rtsp://camera/live", "rtmp://server/live", "https://server/live.m3u8",
            "http://server/video", "udp://host:1234", "tcp://host:1234",
            "videotestsrc ! videoconvert ! appsink",
        ):
            with self.subTest(source=source):
                capture = self.capture(count=1)
                with patch("cv2.VideoCapture", return_value=capture) as open_capture:
                    frames = media.iter_frames(source)
                    self.assertEqual(next(frames).shape, (6, 8, 3))
                    frames.close()
                args = (source, cv2.CAP_GSTREAMER) if source.endswith("appsink") else (source,)
                open_capture.assert_called_once_with(*args)
                capture.release.assert_called_once()

    def test_unknown_metadata_and_failed_capture_release(self):
        capture = self.capture()
        with patch("cv2.VideoCapture", return_value=capture):
            info = media.info("https://server/video")
        self.assertIsNone(info["fps"])
        self.assertIsNone(info["frame_count"])
        capture.release.assert_called_once()

        for opened in (False, True):
            capture = self.capture(count=0, opened=opened)
            with patch("cv2.VideoCapture", return_value=capture):
                with self.assertRaises(OSError):
                    next(iter(media.load(0, stream=True)))
            capture.release.assert_called_once()

    def test_invalid_capture_options(self):
        with self.assertRaises(TypeError):
            media.load(True, stream=True)
        with self.assertRaises(ValueError):
            media.load(-1, stream=True)
        with self.assertRaisesRegex(ValueError, "stream=True"):
            media.load("rtsp://camera/live", indexed=True)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            media.load(0, stream=True, indexed=True)

    def test_prediction_modes_close_capture_and_raw_passes_source(self):
        detector = CaptureDetector()
        capture = self.capture()
        with patch("cv2.VideoCapture", return_value=capture):
            with media.load(0, stream=True, max_frames=4) as source:
                processed = source.transform(preprocessing.resize((4, 3)))
                stream = detector.predict(processed, workers=0, prefetch=0, verbose=False)
                iterator = iter(stream)
                first = next(iterator)
                second = next(iterator)
                self.assertEqual(first.frame_index, 0)
                self.assertEqual(first.image.shape[1::-1], (4, 3))
                first.restore()
                self.assertEqual(first.image.shape[1::-1], (8, 6))
                self.assertEqual(first.source_id, second.source_id)
                stream.close()
        capture.release.assert_called_once()

        capture = self.capture()
        uri = "rtsp://camera/live"
        with patch("cv2.VideoCapture", return_value=capture):
            stream = detector.predict(uri, native=True, stream=True, workers=0, prefetch=0, verbose=False)
            self.assertEqual(next(stream).shape, (6, 8, 3))
            stream.close()
        capture.release.assert_called_once()
        with patch("cv2.VideoCapture") as open_capture:
            with self.assertRaisesRegex(ValueError, "Removed predict"):
                detector.predict(uri, mode="raw", verbose=False)
            with self.assertRaisesRegex(ValueError, "stream=True"):
                detector.predict(uri, verbose=False)
        open_capture.assert_not_called()

"""End-to-end contract tests for Waves 1-5: media + inference refactor."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2 as cv
import numpy as np
from PIL import Image

from klygo import media, preprocessing as p
from klygo.models.detection.base import Detector
from klygo.models.detection._hooks_outputs import ConcatenatedDetectionOutput
from klygo.models.detection._inference import UnsupportedInference
from klygo.models.errors import InvalidConfigError


class _StubDetector(Detector):
    """Lightweight deterministic detector stub for testing Waves 3-5 contracts."""

    def __init__(self, *, input_cfg=None, empty_at_call=None):
        meta = {"model": {}, "post": {}}
        if input_cfg is not None:
            meta["details"] = {"input": input_cfg}
        super().__init__(metadata=meta, backend="Stub")
        self.names = {0: "obj"}
        self.seen_arrays = []
        self.seen_batch_sizes = []
        self._call_idx = 0
        self._empty_at_call = set(empty_at_call or ())

    def forward(self, images, prompt=None, native=False, **kwargs):
        self.seen_batch_sizes.append(len(images))
        self.seen_arrays.extend(images)
        out = []
        for _ in images:
            idx = self._call_idx
            self._call_idx += 1
            if native:
                out.append({"native_idx": idx, "shape": images[0].shape})
            elif idx in self._empty_at_call:
                out.append({"boxes": [], "scores": [], "labels": [], "class_ids": []})
            else:
                out.append(
                    {
                        "boxes": [[50.0, 50.0, 150.0, 150.0]],
                        "scores": [0.9],
                        "labels": ["obj"],
                        "class_ids": [0],
                    }
                )
        return out


class TestMediaInferenceRefactor(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_video(self, frames_count: int = 30, size=(320, 180)) -> Path:
        path = self.root / "clip.mp4"
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 10.0, size)
        try:
            for i in range(frames_count):
                frame = np.full((size[1], size[0], 3), [i * 7 % 256, 40, 220], dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return path

    def test_end_to_end_sampling_restore_and_empty_frame(self):
        # Scaled-down version of the spec walkthrough: 320x180 -> resize 160x90 -> crop (20,10,140,80) = 120x70
        video = self._make_video(frames_count=30, size=(320, 180))
        det = _StubDetector(empty_at_call={2})
        pipe = p.compose(p.resize((160, 90)), p.crop((20, 10, 140, 80)))

        with media.load(
            video, indexed=True, start=10, stop=25, sample_rate=3, max_frames=5
        ) as frames:
            processed = pipe(frames)
            results = det.predict(processed, batch=2, workers=2, prefetch=1, verbose=False)

            self.assertEqual(len(results), 5)
            self.assertEqual(det.seen_batch_sizes, [2, 2, 1])
            self.assertEqual([r.frame_index for r in results], [10, 13, 16, 19, 22])
            self.assertEqual(len(results[2]), 0)

            # Before restore: boxes & sizes are in processed (120x70) space
            self.assertFalse(results[0].is_restored)
            self.assertEqual(results[0].processed_size, (120, 70))
            self.assertEqual(results[0].original_size, (320, 180))
            self.assertEqual(results[0].image_size, (120, 70))
            np.testing.assert_allclose(results[0].boxes[0], [50, 50, 150, 150])

            # Selective restore on frame index 2 (empty box) and frame 0
            results[2].restore()
            self.assertTrue(results[2].is_restored)
            self.assertEqual(results[2].image_size, (320, 180))
            self.assertFalse(results[0].is_restored)

            results[0].restore()
            self.assertTrue(results[0].is_restored)
            self.assertEqual(results[0].image_size, (320, 180))
            # Inverse crop (+20, +10) -> [70, 60, 170, 160]; inverse resize (/0.5) -> [140, 120, 340, 320]
            np.testing.assert_allclose(results[0].boxes[0], [140, 120, 340, 320])
            self.assertTrue(len(results[0].trace) == 2)

            # Restore remaining frames; second restore is idempotent
            results.restore()
            before_again = results[0].boxes.copy()
            results.restore()
            np.testing.assert_allclose(results[0].boxes, before_again)
            self.assertTrue(all(r.is_restored for r in results))

    def test_flat_native_outputs_and_legacy_mode_rejected(self):
        imgs = [np.full((16, 20, 3), [5, 20, 240], dtype=np.uint8) for _ in range(5)]
        det = _StubDetector()

        # Removed legacy mode kwarg rejected
        with self.assertRaises(InvalidConfigError):
            det.predict(imgs, mode="raw", verbose=False)
        with self.assertRaises(InvalidConfigError):
            det.predict(imgs, mode="managed", verbose=False)

        # packed=True invalid for native or stream
        with self.assertRaises(UnsupportedInference):
            det.predict(imgs, native=True, packed=True, verbose=False)
        with self.assertRaises(UnsupportedInference):
            det.predict(imgs, stream=True, packed=True, verbose=False)

        # Flat list for 5 images across batches [2, 2, 1]
        out_native = det.predict(imgs, native=True, batch=2, verbose=False)
        self.assertIsInstance(out_native, list)
        self.assertEqual(len(out_native), 5)
        self.assertEqual([item["native_idx"] for item in out_native], [0, 1, 2, 3, 4])

        # Single image native is STILL a 1-element list (never unwrapped)
        det2 = _StubDetector()
        out_one = det2.predict(imgs[0], native=True, verbose=False)
        self.assertIsInstance(out_one, list)
        self.assertEqual(len(out_one), 1)

        # Native stream yields flat per-image items
        det3 = _StubDetector()
        stream_out = det3.predict(imgs, native=True, stream=True, batch=2, verbose=False)
        self.assertEqual([item["native_idx"] for item in stream_out], [0, 1, 2, 3, 4])

    def test_concatenated_output_native_split_with_empty_middle_frame(self):
        hook = ConcatenatedDetectionOutput()
        payload = {
            "bbox": np.arange(18, dtype=np.float32).reshape(3, 6),
            "bbox_num": np.asarray([2, 0, 1], dtype=np.int64),
        }
        split = hook.split_native(payload, 3)
        self.assertEqual(len(split), 3)
        self.assertEqual(split[0]["bbox"].shape, (2, 6))
        self.assertEqual(split[1]["bbox"].shape, (0, 6))
        self.assertEqual(split[2]["bbox"].shape, (1, 6))

    def test_grayscale_only_restore_reverts_source_to_color(self):
        path = self.root / "color.png"
        Image.new("RGB", (24, 16), (240, 20, 5)).save(path)
        det = _StubDetector()
        with media.load(path) as frames:
            gray_frames = p.grayscale()(frames)
            res = det.predict(gray_frames, verbose=False)
            self.assertFalse(res[0].is_restored)
            res[0].restore()
            self.assertTrue(res[0].is_restored)
            self.assertEqual(res[0].image.getpixel((0, 0)), (240, 20, 5))

    def test_packed_restore_idempotent_and_isolates_neighbors(self):
        video = self._make_video(frames_count=6, size=(64, 48))
        det = _StubDetector()
        with media.load(video, max_frames=3) as frames:
            processed = p.resize((32, 24))(frames)
            packed = det.predict(processed, packed=True, verbose=False)
            packed.restore(index=1)
            self.assertTrue(packed[1].is_restored)
            self.assertFalse(packed[0].is_restored)
            self.assertFalse(packed[2].is_restored)
            snap = packed[1].boxes.copy()
            packed.restore(index=1)
            np.testing.assert_allclose(packed[1].boxes, snap)

    def test_shared_source_config_and_mediaframes_lock(self):
        video = self._make_video(frames_count=30, size=(64, 48))
        det_a = _StubDetector()
        direct = det_a.predict(
            video, start=10, stop=25, sample_rate=3, max_frames=5, batch=2, verbose=False
        )

        det_b = _StubDetector()
        with media.load(video, start=10, stop=25, sample_rate=3, max_frames=5) as frames:
            # Passing ANY source option with MediaFrames (even default sample_rate=1) must fail BEFORE reading
            with self.assertRaises(InvalidConfigError):
                det_b.predict(frames, sample_rate=1, verbose=False)
            with self.assertRaises(InvalidConfigError):
                det_b.predict(frames, max_frames=5, verbose=False)
            with self.assertRaises(InvalidConfigError):
                det_b.predict(frames, stream=False, verbose=False)

            prepared = det_b.predict(frames, batch=2, verbose=False)
            self.assertEqual(
                [f.frame_index for f in direct], [f.frame_index for f in prepared]
            )
            # Borrowed MediaFrames must remain open after predict()
            self.assertEqual(len(frames), 5)

    def test_details_input_metadata_and_validation(self):
        with self.assertRaises(InvalidConfigError):
            _StubDetector(input_cfg={"color": "rgb", "unknown_key": True})

        det = _StubDetector(input_cfg={"color": "rgb", "contiguous": True})
        bgr = np.full((12, 16, 3), [5, 20, 240], dtype=np.uint8)
        det.predict(bgr, verbose=False)
        self.assertEqual(len(det.seen_arrays), 1)
        self.assertTrue(det.seen_arrays[0].flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(det.seen_arrays[0][0, 0], [240, 20, 5])

    def test_active_stream_guard_and_live_drop_oldest_buffer(self):
        # Mock a fast live camera emitting 20 frames
        idx_box = {"n": 0}

        def fake_read():
            if idx_box["n"] >= 20:
                return False, None
            val = idx_box["n"]
            idx_box["n"] += 1
            return True, np.full((16, 20, 3), [val, 10, 200], dtype=np.uint8)

        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.side_effect = lambda prop: 30.0 if prop == cv.CAP_PROP_FPS else 0.0
        cap.read.side_effect = fake_read

        det = _StubDetector()
        with patch("cv2.VideoCapture", return_value=cap):
            with media.load(0, stream=True, buffer_size=2, overflow="drop_oldest") as frames:
                stream_res = det.predict(frames, batch=1, workers=0, prefetch=0, verbose=False)
                # Second concurrent predict must be blocked while stream is active
                with self.assertRaises(RuntimeError):
                    det.predict(np.zeros((8, 8, 3), dtype=np.uint8), verbose=False)
                try:
                    first = next(iter(stream_res))
                    self.assertEqual(len(first), 1)
                finally:
                    stream_res.close()
                # After closing stream, detector accepts new predictions again
                after = det.predict(np.zeros((8, 8, 3), dtype=np.uint8), verbose=False)
                self.assertEqual(len(after), 1)
            cap.release.assert_called()


if __name__ == "__main__":
    unittest.main()

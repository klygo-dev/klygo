"""Contract tests for Wave 2: public media.batches(), MediaBatches, and MediaBatch."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image

from klygo import media, preprocessing as p
from klygo.media import _batches as batches_mod


class TestMediaBatches(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _make_images(self, count: int = 5):
        imgs = []
        for i in range(count):
            arr = np.full((12, 16, 3), [i * 10, 20, 240 - i * 10], dtype=np.uint8)
            imgs.append(arr)
        return imgs

    def _make_video(self, frames_count: int = 12) -> Path:
        path = self.root / "clip.mp4"
        writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 10.0, (32, 24))
        try:
            for i in range(frames_count):
                frame = np.full((24, 32, 3), [i * 15 % 256, 50, 200], dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        return path

    def test_five_images_batch_two_and_drop_last(self):
        imgs = self._make_images(5)
        with media.batches(imgs, batch=2) as it:
            self.assertEqual(len(it), 3)
            out = list(it)
        self.assertEqual([len(b) for b in out], [2, 2, 1])
        self.assertIsInstance(out[2].data, tuple)
        self.assertEqual(len(out[2].data), 1)

        with media.batches(imgs, batch=2, drop_last=True) as it:
            self.assertEqual(len(it), 2)
            out_drop = list(it)
        self.assertEqual([len(b) for b in out_drop], [2, 2])

    def test_validation_and_pil_restrictions(self):
        imgs = self._make_images(2)
        with self.assertRaises(TypeError):
            media.batches("not_a_mediaframes.mp4")
        with self.assertRaises(ValueError):
            media.batches(imgs, batch=0)
        with self.assertRaises(ValueError):
            media.batches(imgs, workers=-1)
        with self.assertRaises(ValueError):
            media.batches(imgs, prefetch=-1)
        with self.assertRaises(ValueError):
            media.batches(imgs, format="pil", stack=True)
        with self.assertRaises(ValueError):
            media.batches(imgs, format="pil", contiguous=True)
        with self.assertRaises(ValueError):
            media.batches(imgs, format="pil", color="bgr")

    def test_stack_contiguous_and_rgb_color(self):
        imgs = self._make_images(4)
        with media.batches(imgs, batch=2, color="rgb", contiguous=True, stack=True) as it:
            items = list(it)
        self.assertEqual(len(items), 2)
        self.assertIsInstance(items[0].data, np.ndarray)
        self.assertEqual(items[0].data.shape, (2, 12, 16, 3))
        self.assertTrue(items[0].data.flags["C_CONTIGUOUS"])
        # BGR [0, 20, 240] -> RGB [240, 20, 0]
        np.testing.assert_array_equal(items[0].data[0, 0, 0], [240, 20, 0])

        # Heterogeneous shapes fail cleanly on stack=True
        mixed = [np.zeros((10, 12, 3), dtype=np.uint8), np.zeros((8, 12, 3), dtype=np.uint8)]
        with self.assertRaisesRegex(ValueError, "shape"):
            list(media.batches(mixed, batch=2, stack=True))

    def test_workers_zero_prefetch_zero_spawns_no_executor(self):
        imgs = self._make_images(3)
        with patch.object(batches_mod, "ThreadPoolExecutor", side_effect=AssertionError("no pool")):
            out = list(media.batches(imgs, batch=2, workers=0, prefetch=0))
        self.assertEqual([len(b) for b in out], [2, 1])

    def test_worker_order_preserved_when_first_item_is_slowest(self):
        imgs = self._make_images(4)
        orig_prepare = batches_mod._prepare_one

        def slow_first(source, position, **kwargs):
            if position == 0:
                time.sleep(0.08)
            return orig_prepare(source, position, **kwargs)

        with patch.object(batches_mod, "_prepare_one", side_effect=slow_first):
            with media.batches(imgs, batch=4, workers=4, prefetch=0) as it:
                batch = next(it)
        self.assertEqual([int(arr[0, 0, 0]) for arr in batch.data], [0, 10, 20, 30])
        self.assertEqual([rec.position for rec in batch.records], [0, 1, 2, 3])

    def test_prefetch_bounds_in_flight_batches(self):
        produced = []

        def gen():
            for i in range(20):
                produced.append(i)
                yield np.full((8, 8, 3), i, dtype=np.uint8)

        with media.batches(gen(), batch=2, workers=0, prefetch=1) as it:
            first = next(it)
            time.sleep(0.05)
            # Consumer took batch 1 (items 0,1); prefetch=1 allows at most 2 more batches ahead
            # (1 already queued + 1 newly submitted after popleft -> <= 6 items read total).
            self.assertLessEqual(len(produced), 6)
            self.assertEqual(len(first), 2)

    def test_error_reports_position_and_preserves_cause(self):
        good = self.root / "good.png"
        Image.new("RGB", (8, 8), (10, 20, 30)).save(good)
        missing = self.root / "missing.png"
        items = [media.LazyImage(good), media.LazyImage(good), media.LazyImage(missing)]
        with self.assertRaises(FileNotFoundError) as ctx:
            list(media.batches(items, batch=2, workers=2, prefetch=1))
        notes = getattr(ctx.exception, "__notes__", [])
        self.assertTrue(any("position=2" in note for note in notes))

    def test_duplicate_proxy_with_random_crop_isolated_records(self):
        src = media.LazyImage(np.arange(10 * 10 * 3, dtype=np.uint8).reshape(10, 10, 3))
        cropped = p.random_crop((4, 4))(src)
        with media.batches([cropped, cropped], batch=2, workers=2) as it:
            batch = next(it)
        self.assertEqual(len(batch.records), 2)
        self.assertEqual(batch.records[0].processed_size, (4, 4))
        self.assertEqual(batch.records[1].processed_size, (4, 4))
        self.assertEqual(batch.records[0].original_size, (10, 10))
        self.assertTrue(len(batch.records[0].trace) >= 1)
        self.assertTrue(len(batch.records[1].trace) >= 1)

    def test_video_stream_len_unavailable_and_borrowed_source_not_closed(self):
        video_path = self._make_video(10)
        with media.load(video_path, stream=True) as frames:
            with media.batches(frames, batch=3, workers=2, prefetch=1, color="bgr") as it:
                with self.assertRaises(TypeError):
                    len(it)
                first = next(it)
                self.assertEqual(len(first), 3)
                self.assertEqual([s.frame_index for s in first.sources], [0, 1, 2])
            # Borrowed MediaFrames must still be usable (not closed by MediaBatches)
            second_pass = list(frames)
            self.assertEqual(len(second_pass), 10)


if __name__ == "__main__":
    unittest.main()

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

    def test_close_before_first_next(self):
        det = _StubDetector()
        img = np.zeros((12, 16, 3), dtype=np.uint8)
        for native_flag in (False, True):
            with self.subTest(native=native_flag):
                stream = det.predict(img, stream=True, native=native_flag, verbose=False)
                stream.close()
                stream.close()  # idempotent
                after = det.predict(img, verbose=False)
                self.assertEqual(len(after), 1)

    def test_split_mismatched_logits_and_field_tuple(self):
        from klygo.models.detection._hooks_outputs import BaseOutputHook

        hook = BaseOutputHook()
        mismatched = {
            "pred_boxes": np.zeros((2, 3, 4), dtype=np.float32),
            "logits": np.zeros((1, 3, 6), dtype=np.float32),
        }
        with self.assertRaisesRegex(UnsupportedInference, "logits"):
            hook.split_native(mismatched, 2)

        field_tuple = (
            np.zeros((2, 3, 4), dtype=np.float32),
            np.zeros((2, 3), dtype=np.float32),
        )
        with self.assertRaisesRegex(UnsupportedInference, "ambiguous field tuple"):
            hook.split_native(field_tuple, 2)

    def test_sampled_indices_in_memory(self):
        images = [np.full((8, 8, 3), i, np.uint8) for i in range(7)]
        for stream in (False, True):
            with self.subTest(stream=stream):
                det = _StubDetector()
                out = det.predict(
                    images,
                    start=1,
                    stop=6,
                    sample_rate=2,
                    max_frames=2,
                    stream=stream,
                    batch=2,
                    verbose=False,
                )
                items = list(out)
                self.assertEqual([r.frame_index for r in items], [1, 3])
                self.assertEqual([int(arr[0, 0, 0]) for arr in det.seen_arrays], [1, 3])

    def test_borrowed_frames_locked_options(self):
        det = _StubDetector()
        imgs = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(3)]
        locked = {
            "stream": False,
            "indexed": False,
            "recursive": False,
            "start": 0,
            "stop": None,
            "sample_rate": 1,
            "max_frames": None,
            "buffer_size": 0,
            "overflow": "block",
            "timeout": None,
        }
        with media.load(imgs) as frames:
            for key, val in locked.items():
                with self.subTest(option=key):
                    with self.assertRaises(InvalidConfigError):
                        det.predict(frames, verbose=False, **{key: val})

    def test_prompt_snapshot_and_reset(self):
        det = _StubDetector()
        img = np.zeros((12, 16, 3), dtype=np.uint8)
        r1 = det.predict(img, prompt=["obj"], verbose=False)
        self.assertEqual(r1[0].metadata["prompt"], ["obj"])
        r2 = det.predict(img, verbose=False)  # omitted prompt reuses saved prompt
        self.assertEqual(r2[0].metadata["prompt"], ["obj"])
        r3 = det.predict(img, prompt=None, verbose=False)  # explicit None resets
        self.assertIsNone(r3[0].metadata["prompt"])
        # predict_native compatibility alias delegates to native=True
        nat = det.predict_native(img, verbose=False)
        self.assertIsInstance(nat, list)
        self.assertEqual(len(nat), 1)

    def test_input_contract_after_init(self):
        from klygo.models.detection._hooks_inputs import ImageBatchInput

        class _LateHookDetector(_StubDetector):
            def __init__(self):
                super().__init__(input_cfg={"color": "rgb"})
                self.input_hook = ImageBatchInput()

        det = _LateHookDetector()
        with self.assertRaisesRegex(InvalidConfigError, "_LateHookDetector"):
            det.predict(np.zeros((8, 8, 3), dtype=np.uint8), verbose=False)

    def test_managed_array_metadata_never_requires_pil(self):
        pixels = np.zeros((160, 160, 3), dtype=np.uint8)
        for options in ({}, {"packed": True}, {"stream": True}):
            with self.subTest(options=options), patch.object(
                media.LazyImage, "to_pil", side_effect=AssertionError("unexpected PIL conversion")
            ):
                frames = list(_StubDetector().predict(
                    [pixels, pixels], batch=2, workers=0, prefetch=0, verbose=False, **options
                ))
                self.assertEqual([frame.frame_index for frame in frames], [0, 1])
                self.assertIsNone(frames[0].source_path)
                frames[0].metadata["predict_config"]["modified"] = True
                self.assertNotIn("modified", frames[1].metadata["predict_config"])

    def test_channel_swap_matches_numpy_with_strided_inputs(self):
        from klygo.models.detection._hooks_inputs import _images

        for channels in (3, 4):
            for dtype in (np.uint8, np.float32):
                pixels = np.arange(6 * 8 * channels, dtype=dtype).reshape(6, 8, channels)
                view = pixels[::-1, ::2]
                actual = _images([view], target_color="RGB")[0]
                np.testing.assert_array_equal(actual, view[..., [2, 1, 0]])
                self.assertTrue(actual.flags.c_contiguous)

    def test_restore_duplicate_source(self):
        src = media.LazyImage(np.arange(16 * 16 * 3, dtype=np.uint8).reshape(16, 16, 3))
        cropped = p.random_crop((8, 8))(src)
        det = _StubDetector()
        packed = det.predict([cropped, cropped], packed=True, batch=2, workers=0, prefetch=0, verbose=False)
        self.assertEqual(len(packed), 2)
        packed.restore(index=0)
        self.assertTrue(packed[0].is_restored)
        self.assertFalse(packed[1].is_restored)
        self.assertEqual(packed[0].image_size, (16, 16))
        self.assertEqual(packed[1].image_size, (8, 8))

    def test_crop_does_not_retain_large_pixel_buffer(self):
        from klygo.media._batches import _compact_crop

        image = np.arange(128 * 128 * 3, dtype=np.uint8).reshape(128, 128, 3)
        crop = image[:16, :16, ::-1]
        compact = _compact_crop(crop)
        np.testing.assert_array_equal(compact, crop)
        self.assertFalse(np.shares_memory(image, compact))
        self.assertIs(_compact_crop(image), image)

    def test_network_capture_passes_timeout_to_opencv(self):
        import cv2

        cap = MagicMock()
        cap.isOpened.return_value = True
        cap.get.return_value = 0
        cap.read.return_value = (True, np.zeros((4, 4, 3), dtype=np.uint8))
        with patch("cv2.VideoCapture", return_value=cap) as open_capture:
            with media.load("rtsp://example.invalid/test", stream=True, timeout=1.25) as frames:
                next(iter(frames))
            open_capture.assert_called_once_with(
                "rtsp://example.invalid/test", cv2.CAP_ANY,
                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 1250, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1250],
            )

    def test_blocked_capture_shutdown(self):
        import threading

        for buffer_size in (0, 2):
            for block_open in (False, True):
                with self.subTest(buffer_size=buffer_size, block_open=block_open):
                    gate = threading.Event()
                    released = threading.Event()
                    cap = MagicMock()
                    cap.isOpened.return_value = True
                    cap.get.return_value = 0
                    cap.release.side_effect = released.set

                    def open_capture(*args):
                        if block_open:
                            gate.wait(2)
                        return cap

                    def blocking_read():
                        gate.wait(2)
                        return False, None

                    cap.read.side_effect = blocking_read
                    try:
                        with patch("cv2.VideoCapture", side_effect=open_capture):
                            start = time.monotonic()
                            with media.load(0, stream=True, buffer_size=buffer_size, timeout=0.1) as frames:
                                with self.assertRaises(TimeoutError):
                                    next(iter(frames))
                            self.assertLess(time.monotonic() - start, 1.0)
                    finally:
                        gate.set()
                    self.assertTrue(released.wait(1))
                    cap.release.assert_called_once()

    def test_indexed_png_paths_are_never_video_frames(self):
        paths = [self.root / f"{idx}.png" for idx in range(3)]
        for idx, path in enumerate(paths):
            Image.new("RGB", (12 + idx, 8), (20, 40, 80 + idx)).save(path)
        sources = [media.LazyImage(path) for path in paths]
        with patch("cv2.VideoCapture", side_effect=AssertionError("Unexpected video decoder")):
            for kwargs in ({}, {"stream": True}, {"indexed": True}):
                with media.load(sources, **kwargs) as frames:
                    with media.batches(frames, batch=2, workers=2, prefetch=1) as batches:
                        rows = [(src.frame_index, src.size, int(arr[0, 0, 0]))
                                for batch in batches
                                for src, arr in zip(batch.sources, batch.data, strict=True)]
                    self.assertEqual(rows, [(i, (12 + i, 8), 80 + i) for i in range(3)])
        self.assertTrue(all(src.frame_index is None for src in sources))

    def test_owned_sources_close_once(self):
        image = np.zeros((10, 10, 3), np.uint8)
        for native in (False, True):
            for consume in ("none", "first", "all"):
                frames = media.load([image, image], stream=True)
                with patch.object(media, "load", return_value=frames), patch.object(
                    frames, "close", wraps=frames.close
                ) as close:
                    result = _StubDetector().predict(image, native=native, stream=True, verbose=False)
                    if consume == "first":
                        next(iter(result))
                    elif consume == "all":
                        list(result)
                    result.close()
                    result.close()
                    close.assert_called_once()

    def test_native_benchmark_pairs_each_sdk_batch_with_its_images(self):
        from klygo.models import _benchmark_performance as bench

        images = [np.full((10, 10, 3), i, np.uint8) for i in range(5)]
        for stream in (False, True):
            for size in (1, 2, 5, 8):
                det = _StubDetector()
                det.model = MagicMock()
                adapter = MagicMock()

                def prepare(part, prompt, trace):
                    def convert(payload):
                        return [(int(image[0, 0, 0]), item["native_idx"])
                                for image, item in zip(part, payload, strict=True)]
                    return MagicMock(convert=convert)

                adapter.prepare.side_effect = prepare
                with patch.object(bench.utils, "_benchmark_runtime", return_value=(None, lambda: None)):
                    results = bench._native(det, adapter, images, None, size, 0, 0, stream, {})
                self.assertEqual(results[0], [(i, i) for i in range(5)])
                self.assertNotIn("_split_native_batch", det.__dict__)

    def test_invalid_native_field_tuple_and_counts(self):
        from klygo.models.detection._hooks_outputs import BaseOutputHook

        with self.assertRaises(UnsupportedInference):
            BaseOutputHook().split_native((np.zeros((2, 3, 4)), np.ones(2)), 2)
        for counts in ([1, -1], [1, 2], [0, 1], [1.5, 0.5]):
            with self.assertRaises(UnsupportedInference):
                ConcatenatedDetectionOutput().split_native((np.zeros((2, 6)), np.array(counts)), 2)

    def test_directory_indices_survive_sampling_and_reordering(self):
        for i in range(6):
            Image.new("RGB", (10, 8), (0, 0, i)).save(self.root / f"{i}.png")
        for opts in ({}, {"stream": True}, {"indexed": True}):
            with self.subTest(opts=opts), media.load(
                self.root, start=1, sample_rate=2, max_frames=2, **opts
            ) as frames:
                if opts.get("indexed"):
                    self.assertEqual([im.frame_index for im in frames[::-1]], [3, 1])
                out = list(_StubDetector().predict(frames, batch=2, verbose=False))
                self.assertEqual([(Path(r.source_path).stem, r.frame_index) for r in out],
                                 [("1", 1), ("3", 3)])

    def test_custom_native_mapping_requires_explicit_semantics(self):
        from klygo.models.detection._hooks_outputs import BaseOutputHook

        class CustomOutput(BaseOutputHook):
            native_batch_keys = BaseOutputHook.native_batch_keys | {"vectors"}
            native_shared_keys = {"anchors"}

        payload = {"boxes": np.zeros((2, 1, 4)), "embeddings": np.array([[11], [22]])}
        self.assertEqual([r["embeddings"].tolist() for r in BaseOutputHook().split_native(payload, 2)],
                         [[11], [22]])
        payload.update(vectors=np.arange(2), anchors=np.ones((2, 4)))
        with self.assertRaisesRegex(UnsupportedInference, "vectors"):
            BaseOutputHook().split_native(payload, 2)
        rows = CustomOutput().split_native(payload, 2)
        self.assertEqual([r["vectors"] for r in rows], [0, 1])
        self.assertTrue(all(r["anchors"] is payload["anchors"] for r in rows))
        payload["vectors"] = np.arange(3)
        with self.assertRaisesRegex(UnsupportedInference, "vectors"):
            CustomOutput().split_native(payload, 2)

    def test_predict_native_rejects_ignored_metadata(self):
        with self.assertRaisesRegex(InvalidConfigError, "metadata"):
            _StubDetector().predict_native(np.zeros((8, 8, 3), np.uint8), metadata={})

    def test_benchmark_public_predict_kwargs(self):
        from klygo.models._benchmark import _cases

        det = _StubDetector()
        called_kwargs = []
        orig_predict = det.predict

        def spy_predict(source, **kwargs):
            called_kwargs.append(dict(kwargs))
            return orig_predict(source, **kwargs)

        det.predict = spy_predict
        imgs = [Image.new("RGB", (16, 16), (20, 40, 200)) for _ in range(3)]
        vid = self._make_video(frames_count=6, size=(32, 24))
        for name, action, expected, skip in _cases(
            det,
            imgs,
            vid,
            self.root,
            {},
            input_root=self.root,
            video_count=6,
            stream=True,
            packed=False,
            mode=("managed", "native"),
        ):
            if name in ("modes/managed/s0p0", "modes/native/s0p0", "sampling/stride_2", "cleanup/early_stream_close"):
                action()
        self.assertTrue(len(called_kwargs) >= 4)
        for kw in called_kwargs:
            self.assertNotIn("mode", kw)
            self.assertNotIn("vid_stride", kw)


if __name__ == "__main__":
    unittest.main()

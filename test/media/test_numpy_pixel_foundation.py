"""Comprehensive contract tests for Wave 1: NumPy as internal pixel foundation."""

import tempfile
import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps

from klygo import files, media, preprocessing as p
from klygo.models.detection.base import Detector


class _StubPILDetector(Detector):
    def __init__(self):
        super().__init__(metadata={"model": {}, "post": {}}, backend="StubPIL")
        self.seen_types = []

    def forward(self, images, prompt=None, native=False, **kwargs):
        pil_images = [media.to_pil(img) for img in images]
        self.seen_types.extend(type(img) for img in pil_images)
        if native:
            return [{"count": len(images)} for _ in images]
        return [{"boxes": [[1.0, 2.0, 10.0, 12.0]], "scores": [0.9], "labels": ["obj"]} for _ in images]


class _StubNumPyDetector(Detector):
    input_format = "rgb"

    def __init__(self):
        super().__init__(metadata={"model": {}, "post": {}}, backend="StubNumPy")
        self.seen_types = []

    def forward(self, images, prompt=None, native=False, **kwargs):
        self.seen_types.extend(type(img) for img in images)
        if native:
            return [{"count": len(images)}]
        return [{"boxes": [[1.0, 2.0, 10.0, 12.0]], "scores": [0.9], "labels": ["obj"]} for _ in images]


def _write_test_video(path, count=6, size=(64, 48)):
    writer = cv.VideoWriter(str(path), cv.VideoWriter_fourcc(*"mp4v"), 10.0, size)
    try:
        for i in range(count):
            frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            frame[..., 2] = (i * 30) % 256  # red channel in BGR
            frame[..., 0] = 200
            writer.write(frame)
    finally:
        writer.release()


class TestWave1NumPyPixelFoundation(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = files.path(self._tmp.name)

    def test_default_decode_preprocessing_array_never_calls_pil(self):
        path = self.root / "sample.png"
        rgb_src = np.zeros((40, 60, 3), dtype=np.uint8)
        rgb_src[:, :, 0] = 210
        rgb_src[:, :, 1] = 40
        rgb_src[:, :, 2] = 15
        Image.fromarray(rgb_src).save(path)

        pipeline = p.compose(p.resize((30, 20)), p.center_crop((16, 16)))

        with (
            patch("PIL.Image.open", side_effect=AssertionError("PIL.Image.open must not run")),
            patch("PIL.Image.fromarray", side_effect=AssertionError("PIL.Image.fromarray must not run")),
        ):
            with media.load(path) as frames:
                processed = pipeline(frames[0])
                rgb = processed.to_array(color="rgb", cache=True)
                bgr = processed.to_array(color="bgr", cache=True)

        self.assertEqual(rgb.shape, (16, 16, 3))
        self.assertEqual(bgr.shape, (16, 16, 3))
        np.testing.assert_array_equal(rgb[0, 0], [210, 40, 15])
        np.testing.assert_array_equal(bgr[0, 0], [15, 40, 210])

    def test_cache_reuses_processed_result_across_colors_and_pil_boundary(self):
        path = self.root / "cache_test.png"
        Image.new("RGB", (40, 30), (180, 60, 20)).save(path)
        calls = []

        def count_calls(arr):
            calls.append(arr.shape)
            return arr

        pipeline = p.compose(p.resize((20, 15)), p.custom(count_calls))
        with media.load(path) as frames:
            image = pipeline(frames[0])
            rgb = image.to_array(color="rgb", cache=True)
            bgr = image.to_array(color="bgr", cache=True)
            pil = image.to_pil(cache=True)

        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(rgb[0, 0], [180, 60, 20])
        np.testing.assert_array_equal(bgr[0, 0], [20, 60, 180])
        self.assertIsInstance(pil, Image.Image)
        self.assertEqual(pil.getpixel((0, 0)), (180, 60, 20))

        # Mutating returned BGR copy/view must not corrupt cached RGB on next read
        image.unload()
        self.assertFalse(image.is_loaded)
        _ = image.to_array(color="rgb", cache=True)
        self.assertEqual(len(calls), 2)

    def test_video_stream_without_pil_and_close_semantics(self):
        video_path = self.root / "clip.mp4"
        _write_test_video(video_path, count=6, size=(64, 48))
        pipeline = p.resize((32, 24))

        # 1. Context manager path — zero PIL created
        with (
            patch("PIL.Image.fromarray", side_effect=AssertionError("PIL.Image.fromarray must not run")),
            media.load(video_path, stream=True) as frames,
        ):
            processed = pipeline(frames)
            collected = [frame.to_array(color="rgb") for frame in processed]

        self.assertEqual(len(collected), 6)
        self.assertEqual(collected[0].shape, (24, 32, 3))

        # 2. Manual try/finally with early break + idempotent close + materialized pixels survive
        frames = media.load(video_path, stream=True)
        kept = None
        try:
            for idx, frame in enumerate(frames):
                kept = frame.to_array(color="rgb")
                if idx == 1:
                    break
        finally:
            frames.close()
            frames.close()  # idempotent

        self.assertIsNotNone(kept)
        self.assertEqual(kept.shape, (48, 64, 3))
        self.assertEqual(len(frames._active_readers), 0)

    def test_unicode_windows_path_decode(self):
        unicode_path = self.root / "ảnh_tiếng_việt_日本語_é.png"
        expected = np.full((18, 24, 3), [12, 134, 245], dtype=np.uint8)
        Image.fromarray(expected).save(unicode_path)

        frame = media.load(unicode_path)[0]
        actual = frame.to_array(color="rgb")
        np.testing.assert_array_equal(actual, expected)

    def test_grayscale_rgba_palette_transparency_and_exif_orientation(self):
        # Grayscale
        gray_path = self.root / "gray.png"
        gray_arr = np.full((12, 16), 123, dtype=np.uint8)
        Image.fromarray(gray_arr, mode="L").save(gray_path)
        gray_frame = media.load(gray_path)[0]
        self.assertEqual(gray_frame.to_array(color="gray").shape, (12, 16))
        self.assertEqual(gray_frame.to_pil().mode, "L")

        # RGBA preserves alpha on default to_pil() and to_array(color='rgba')
        rgba_path = self.root / "rgba.png"
        rgba_arr = np.full((10, 14, 4), [200, 100, 50, 77], dtype=np.uint8)
        Image.fromarray(rgba_arr, mode="RGBA").save(rgba_path)
        rgba_frame = media.load(rgba_path)[0]
        np.testing.assert_array_equal(rgba_frame.to_array(color="rgba"), rgba_arr)
        self.assertEqual(rgba_frame.to_pil().mode, "RGBA")
        self.assertEqual(rgba_frame.to_pil().getpixel((0, 0)), (200, 100, 50, 77))

        # Palette PNG with transparency
        pal_path = self.root / "palette_trns.png"
        im_p = Image.new("P", (12, 12), 0)
        im_p.putpalette([255, 0, 0, 0, 255, 0] + [0] * 762)
        im_p.save(pal_path, format="PNG", transparency=0)
        pal_rgba = media.load(pal_path)[0].to_array(color="rgba")
        self.assertEqual(pal_rgba.shape, (12, 12, 4))
        self.assertEqual(int(pal_rgba[0, 0, 3]), 0)

        # EXIF orientation 6 (90 CW): stored 24x12 -> transposed 12x24
        exif_path = self.root / "exif6.jpg"
        raw_im = Image.new("RGB", (24, 12), (20, 40, 200))
        for y in range(12):
            for x in range(6):
                raw_im.putpixel((x, y), (220, 30, 30))
        exif = raw_im.getexif()
        exif[274] = 6
        raw_im.save(exif_path, format="JPEG", quality=98, exif=exif)

        expected_pil = ImageOps.exif_transpose(Image.open(exif_path))
        frame_exif = media.load(exif_path)[0]
        self.assertEqual(frame_exif.size, expected_pil.size)
        decoded = frame_exif.to_array(color="rgb")
        self.assertEqual((decoded.shape[1], decoded.shape[0]), expected_pil.size)
        # Top strip must be red (rotated 90 CW from left strip)
        self.assertGreater(int(decoded[1, 6, 0]), 150)
        self.assertGreater(int(decoded[20, 6, 2]), 150)

    def test_16bit_png_and_float_arrays_preserved_and_guarded_at_pil_boundary(self):
        # 16-bit PNG
        png16_path = self.root / "depth16.png"
        arr16 = np.full((12, 16), 42000, dtype=np.uint16)
        ok, enc = cv.imencode(".png", arr16)
        self.assertTrue(ok)
        png16_path.write_bytes(enc.tobytes())

        frame16 = media.load(png16_path)[0]
        out16 = frame16.to_array(color="gray")
        self.assertEqual(out16.dtype, np.uint16)
        np.testing.assert_array_equal(out16, arr16)
        with self.assertRaisesRegex(TypeError, "uint8"):
            frame16.to_pil()

        # float64 array
        arr64 = np.full((8, 10, 3), 0.75, dtype=np.float64)
        frame64 = media.load(arr64)[0]
        self.assertEqual(frame64.to_array(color="rgb").dtype, np.float64)
        self.assertEqual(frame64.to_array(color="bgr").dtype, np.float64)
        self.assertEqual(frame64.to_array(color="gray").dtype, np.float64)
        with self.assertRaisesRegex(TypeError, "uint8"):
            frame64.to_pil()

    def test_caller_inputs_are_never_mutated(self):
        arr = np.full((16, 20, 3), [10, 20, 30], dtype=np.uint8)
        arr_copy = arr.copy()
        _ = p.compose(p.brightness(1.5), p.flip(True), p.resize((8, 8)))(arr)
        np.testing.assert_array_equal(arr, arr_copy)

        pil_in = Image.new("RGB", (16, 16), (50, 100, 150))
        _ = p.compose(p.invert(), p.resize((8, 8)))(pil_in)
        self.assertEqual(pil_in.getpixel((0, 0)), (50, 100, 150))

    def test_model_wrapper_pil_and_numpy_boundary_smoke(self):
        path = self.root / "wrapper_smoke.png"
        Image.new("RGB", (32, 24), (100, 150, 200)).save(path)

        pil_det = _StubPILDetector()
        np_det = _StubNumPyDetector()

        pil_res = pil_det.predict(path, verbose=False)
        np_res = np_det.predict(path, verbose=False)

        self.assertEqual(len(pil_res), 1)
        self.assertEqual(len(np_res), 1)
        self.assertTrue(all(issubclass(t, Image.Image) for t in pil_det.seen_types))
        self.assertTrue(all(issubclass(t, np.ndarray) for t in np_det.seen_types))

    def test_no_backend_no_frame_load_and_bgr_default(self):
        path = self.root / "bgr_default.png"
        Image.new("RGB", (16, 12), (240, 20, 5)).save(path)

        with self.assertRaises(TypeError):
            media.load(path, backend="pil")
        with self.assertRaises(TypeError):
            media.LazyImage(path, backend="opencv")

        frame = media.load(path)[0]
        with self.assertRaisesRegex(AttributeError, "removed"):
            frame.load()

        default_arr = frame.to_array()
        np.testing.assert_array_equal(default_arr[0, 0], [5, 20, 240])
        np.testing.assert_array_equal(frame.to_array(color="rgb")[0, 0], [240, 20, 5])


if __name__ == "__main__":
    unittest.main()

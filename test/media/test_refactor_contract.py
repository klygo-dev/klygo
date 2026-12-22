"""Regression tests for color ownership, in-memory sources and geometry."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import files, graphics, media, preprocessing as p
from klygo.models.detection.results import Detection


class TestRefactorMedia(unittest.TestCase):
    def test_memory_sources_reuse_references_and_survive_unload(self):
        pixels = np.full((7, 11, 3), [240, 20, 5], dtype=np.uint8)
        frame = media.load(pixels)[0]
        self.assertTrue(np.shares_memory(frame.to_array(), pixels))
        self.assertIs(media.load(frame)[0], frame)
        frames = media.load([frame, Image.fromarray(pixels)])
        self.assertIs(media.load(frames), frames)
        frame.unload()
        np.testing.assert_array_equal(frame.to_array(), pixels)
        np.testing.assert_array_equal(frame.copy().to_array(), pixels)

    def test_memory_stream_sampling_and_indexing(self):
        images = [np.full((3, 4, 3), i, np.uint8) for i in range(6)]
        frames = media.load(images, stream=True, sample_rate=2, max_frames=2)
        self.assertEqual([int(f.to_array()[0, 0, 0]) for f in frames], [0, 2])
        indexed = media.load(images, indexed=True)
        self.assertEqual(int(indexed[3].to_array()[0, 0, 0]), 3)
        transformed = indexed.transform(p.resize((2, 2)))
        self.assertEqual(transformed[3].to_array().shape, (2, 2, 3))
        self.assertEqual(indexed[3].to_array().shape, (3, 4, 3))
        with self.assertRaises(ValueError):
            media.load(images, stream=True, indexed=True)

    def test_opencv_rgb_roundtrip_and_save_preserve_alpha(self):
        pixels_bgra = np.full((6, 9, 4), [5, 20, 240, 91], dtype=np.uint8)
        pixels_rgba = np.full((6, 9, 4), [240, 20, 5, 91], dtype=np.uint8)
        with tempfile.TemporaryDirectory() as temporary:
            path = files.path(temporary) / "rgba.png"
            media.save(path, pixels_bgra)
            np.testing.assert_array_equal(np.asarray(Image.open(path)), pixels_rgba)
            lazy = media.load(path)[0]
            np.testing.assert_array_equal(lazy.to_array()[0, 0], pixels_bgra[0, 0, :3])
            rgba = media.load(path)[0].to_array(color="rgba")
            np.testing.assert_array_equal(rgba, pixels_rgba)
        frame = media.load(pixels_bgra)[0]
        bgra = frame.to_array(color="bgra")
        np.testing.assert_array_equal(bgra[0, 0], [5, 20, 240, 91])
        np.testing.assert_array_equal(media.to_array(bgra, color="rgba"), pixels_rgba)

    def test_float_pixels_are_not_quantized(self):
        pixels = np.full((3, 4, 3), 450.5, dtype=np.float32)
        frame = media.load(pixels)[0]
        np.testing.assert_array_equal(frame.to_array(), pixels)
        self.assertEqual(frame.to_array().dtype, np.float32)
        np.testing.assert_array_equal(np.asarray(frame), pixels)
        np.testing.assert_array_equal(
            np.asarray(p.resize((2, 2))(frame)),
            np.full((2, 2, 3), 450.5, np.float32),
        )
        with self.assertRaisesRegex(TypeError, "uint8"):
            frame.to_pil()

    def test_no_pipeline_skips_executor_and_pil(self):
        frame = media.load(np.zeros((3, 4, 3), np.uint8))[0]
        with patch("klygo.preprocessing.core.execute_pipeline", side_effect=AssertionError("executor")), patch("PIL.Image.fromarray", side_effect=AssertionError("PIL")):
            self.assertEqual(frame.to_array(color="bgr").shape, (3, 4, 3))

    def test_plot_formats_and_save_do_not_change_source(self):
        pixels_bgr = np.full((20, 30, 3), [5, 20, 240], np.uint8)
        pixels_rgb = np.full((20, 30, 3), [240, 20, 5], np.uint8)
        frame = Detection([], source=pixels_bgr, image_size=(30, 20))
        self.assertEqual(frame.plot(format="pil").mode, "RGB")
        np.testing.assert_array_equal(frame.plot(format="rgb"), pixels_rgb)
        np.testing.assert_array_equal(frame.plot(format="bgr")[0, 0], [5, 20, 240])
        with tempfile.TemporaryDirectory() as temporary:
            path = files.path(temporary) / "plot.png"
            frame.save(path)
            np.testing.assert_array_equal(np.asarray(Image.open(path)), pixels_rgb)
        np.testing.assert_array_equal(pixels_bgr[0, 0], [5, 20, 240])

    def test_bgr_graphics_matches_rgb_render(self):
        rgb = np.full((80, 120, 3), [240, 20, 5], np.uint8)
        bgr = rgb[..., ::-1].copy()
        args = dict(labels=["test"], box_color=(20, 220, 70), line_width=2)
        expected = graphics.draw(rgb, [[10, 10, 50, 50]], **args)
        actual = graphics.draw(bgr, [[10, 10, 50, 50]], color="bgr", **args)
        np.testing.assert_array_equal(actual[..., ::-1], expected)
        np.testing.assert_array_equal(bgr, rgb[..., ::-1])


class TestRefactorPreprocessing(unittest.TestCase):
    def test_actual_rounded_geometry_restores_both_axes(self):
        image = media.load(np.zeros((31, 53, 3), np.uint8))[0]
        for operation in (p.letterbox((40, 40)), p.fit((40, 40))):
            with self.subTest(name=operation.name):
                processed = operation(image)
                processed.to_array()
                step = p.get_trace(processed)[0]
                sx, sy = step["scale"]
                dx, dy = step.get("padding", (0, 0))[:2]
                if "crop" in step:
                    dx, dy = (-step["crop"][0], -step["crop"][1])
                box = [[dx, dy, 53*sx+dx, 31*sy+dy]]
                np.testing.assert_allclose(p.restore_boxes(box, [step]), [[0, 0, 53, 31]])

    def test_float_numeric_soft_mask_and_convolution(self):
        image = np.full((5, 7, 3), 300.5, np.float32)
        np.testing.assert_allclose(p.brightness(2)(image), 601)
        mask = np.full((5, 7), 0.25, np.float32)
        np.testing.assert_allclose(p.apply_mask(mask)(image), 75.125)
        # Negative intermediates must survive until scale and offset are applied.
        image = np.full((5, 7, 3), 100, np.uint8)
        np.testing.assert_array_equal(p.convolve([[-1]], scale=-1, offset=20)(image), 120)
        np.testing.assert_array_equal(image, 100)

    def test_center_crop_pads_symmetrically_and_records_origin(self):
        frame = media.load(np.full((3, 5, 3), 255, np.uint8))[0]
        cropped = p.center_crop((9, 7))(frame)
        pixels = cropped.to_array()
        np.testing.assert_array_equal(pixels[2:5, 2:7], 255)
        np.testing.assert_array_equal(pixels[:2], 0)
        np.testing.assert_allclose(p.restore_boxes([[2, 2, 7, 5]], p.get_trace(cropped)), [[0, 0, 5, 3]])

    def test_local_numpy_seed_does_not_change_global_rng(self):
        np.random.seed(13)
        state = np.random.get_state()
        pipeline = p.compose(p.seed(9), p.random_crop((5, 5)), p.random_erasing(1))
        image = np.arange(20*30*3, dtype=np.uint8).reshape(20, 30, 3)
        np.testing.assert_array_equal(pipeline(image), pipeline(image))
        current = np.random.get_state()
        np.testing.assert_array_equal(state[1], current[1])
        self.assertEqual(state[2:], current[2:])

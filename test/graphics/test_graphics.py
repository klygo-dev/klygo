"""Behavioral tests for public visualization helpers."""

import importlib
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import matplotlib
from PIL import Image

from klygo import files, graphics

matplotlib.use("Agg", force=True)


class TestVisual(unittest.TestCase):
    def test_draw_bboxes_preserves_input_and_output_type(self):
        pixels = np.full((48, 64, 3), 255, dtype=np.uint8)
        result = graphics.draw(pixels, [[10, 10, 30, 30]],
                                    labels=["apple"], scores=[0.95],
                                    box_color=(255, 0, 0))
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape, pixels.shape)
        self.assertTrue(np.all(pixels == 255))
        self.assertFalse(np.array_equal(result, pixels))

        image = Image.fromarray(pixels)
        annotated = graphics.draw(image, [[10, 10, 30, 30]],
                                       show_labels=False, show_scores=False)
        self.assertIsInstance(annotated, Image.Image)
        self.assertEqual(image.getpixel((10, 10)), (255, 255, 255))

    def test_draw_annotator_integration(self):
        pixels = np.full((100, 100, 3), 200, dtype=np.uint8)
        self.assertTrue(callable(graphics.draw))
        res = graphics.draw(pixels, [[10, 10, 60, 60]], labels=["0 person"], scores=[0.88])
        self.assertIsInstance(res, np.ndarray)
        self.assertFalse(np.array_equal(res, pixels))

    def test_show_image_auto_uses_desktop_viewer_outside_notebook(self):
        image = Image.new("RGB", (20, 10))
        show_image_module = importlib.import_module("klygo.graphics.show_image")
        with patch.object(show_image_module, "_is_notebook", return_value=False):
            with patch.object(Image.Image, "show") as shown:
                graphics.show(image, title="preview", width=40)
        shown.assert_called_once_with(title="preview")

    def test_show_image_height_and_mutual_exclusion_with_lazy_image(self):
        image = Image.new("RGB", (20, 10))
        with patch("matplotlib.pyplot.imshow") as imshow, patch("matplotlib.pyplot.show"):
            graphics.show(image, title="by-h", height=20, backend="matplotlib")
            self.assertEqual(imshow.call_args.args[0].size, (40, 20))
        with self.assertRaises(ValueError):
            graphics.show(image, width=40, height=20)

        with tempfile.TemporaryDirectory() as directory:
            path = files.path(directory) / "sample.png"
            image.save(path)
            from klygo import media
            frames = media.load(path, verbose=False)
            with patch("matplotlib.pyplot.imshow") as imshow, patch("matplotlib.pyplot.show"):
                frames[0].show(title="lazy", height=20, backend="matplotlib")
                self.assertEqual(imshow.call_args.args[0].size, (40, 20))
            with self.assertRaises(ValueError):
                frames[0].show(width=40, height=20)

    def test_plot_dataset_stats_counts_label_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = files.path(directory)
            files.mkdir(root / "images")
            files.mkdir(root / "labels")
            files.save(root / "data.yaml", "names: [cat, dog]\nnc: 2\n")
            Image.new("RGB", (8, 8)).save(root / "images" / "sample.png")
            files.save(root / "labels" / "sample.txt",
                       "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n0 0.2 0.2 0.1 0.1\n")
            with patch("matplotlib.pyplot.show"), patch("matplotlib.pyplot.bar") as bar:
                graphics.dataset_stats(root)
            self.assertEqual(list(bar.call_args.args[0]), ["cat", "dog"])
            self.assertEqual(list(bar.call_args.args[1]), [2, 1])

    def test_plot_dataset_stats_preserves_sparse_class_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = files.path(directory)
            files.mkdir(root / "images")
            files.mkdir(root / "labels")
            files.save(root / "data.yaml", {"names": {2: "cat", 5: "dog"}}, verbose=False)
            Image.new("RGB", (8, 8)).save(root / "images" / "sample.png")
            files.save(root / "labels" / "sample.txt", "2 0.5 0.5 0.2 0.2\n5 0.3 0.3 0.1 0.1\n", verbose=False)
            with patch("matplotlib.pyplot.show"), patch("matplotlib.pyplot.bar") as bar:
                graphics.dataset_stats(root)
            self.assertEqual(list(bar.call_args.args[0]), ["cat", "dog"])
            self.assertEqual(list(bar.call_args.args[1]), [1, 1])

    def test_close_figures(self):
        import matplotlib.pyplot as plt
        fig1 = plt.figure()
        fig2 = plt.figure()
        self.assertTrue(plt.fignum_exists(fig1.number))
        self.assertTrue(plt.fignum_exists(fig2.number))
        graphics.close(fig1)
        self.assertFalse(plt.fignum_exists(fig1.number))
        self.assertTrue(plt.fignum_exists(fig2.number))
        graphics.close()
        self.assertFalse(plt.fignum_exists(fig2.number))

    def test_draw_independent_of_ultralytics_and_palette_deterministic(self):
        draw_mod = importlib.import_module("klygo.graphics.draw_bboxes")
        self.assertFalse(hasattr(draw_mod, "ULTRALYTICS_HEX"))
        self.assertFalse(hasattr(draw_mod, "ULTRALYTICS_PALETTE"))
        self.assertFalse(hasattr(draw_mod, "_get_yolo_colors"))
        self.assertEqual(len(draw_mod.COLOR_PALETTE), 20)
        self.assertEqual(len(set(draw_mod.COLOR_PALETTE)), 20)

        legacy_hex = {
            "042AFF", "0BDBEB", "FF9500", "00DFB7", "3B82F6",
            "FF6FDD", "FF444F", "CCED00", "00F344", "BD00FF",
            "00B4FF", "DD00BA", "00FFFF", "26C000", "01FFB3",
            "7D24FF", "E02424", "FF1B6C", "FC6D2F", "A2FF0B",
        }
        palette_hex = {f"{r:02X}{g:02X}{b:02X}" for r, g, b in draw_mod.COLOR_PALETTE}
        self.assertTrue(palette_hex.isdisjoint(legacy_hex))

        img = np.full((120, 160, 3), 240, dtype=np.uint8)
        with patch.dict(sys.modules, {"ultralytics": None, "ultralytics.utils.plotting": None}):
            out1 = graphics.draw(img, [[10, 10, 50, 50]], labels=["person"], scores=[0.91])
            out2 = graphics.draw(img, [[10, 10, 50, 50]], labels=["person"], scores=[0.91])
        self.assertTrue(np.array_equal(out1, out2))

    def test_draw_opencv_default_and_pillow_unicode_routing(self):
        draw_mod = importlib.import_module("klygo.graphics.draw_bboxes")
        img = np.full((120, 160, 3), 255, dtype=np.uint8)

        with patch.object(draw_mod, "_render_opencv", wraps=draw_mod._render_opencv) as cv_spy, \
             patch.object(draw_mod, "_render_pillow", wraps=draw_mod._render_pillow) as pil_spy:
            out_ascii = graphics.draw(img, [[15, 20, 90, 90]], labels=["car"], scores=[0.85])
            self.assertEqual(cv_spy.call_count, 1)
            self.assertEqual(pil_spy.call_count, 0)
            self.assertFalse(np.array_equal(out_ascii, img))

        with patch.object(draw_mod, "_render_opencv", wraps=draw_mod._render_opencv) as cv_spy, \
             patch.object(draw_mod, "_render_pillow", wraps=draw_mod._render_pillow) as pil_spy:
            out_uni = graphics.draw(img, [[15, 20, 90, 90]], labels=["người"], scores=[0.85])
            self.assertEqual(cv_spy.call_count, 0)
            self.assertEqual(pil_spy.call_count, 1)
            self.assertFalse(np.array_equal(out_uni, img))

    def test_draw_rgb_bgr_consistency_alpha_grayscale_and_lazy_image(self):
        # Canonical RGB ordering: pure red box_color=(255, 0, 0) must write R=255, B=0
        rgb_arr = np.zeros((80, 80, 3), dtype=np.uint8)
        for backend in ("opencv", "pillow"):
            out = graphics.draw(
                rgb_arr,
                [[10, 10, 60, 60]],
                show_labels=False,
                show_scores=False,
                box_color=(255, 0, 0),
                line_width=2,
                backend=backend,
            )
            self.assertGreater(int(out[:, :, 0].max()), 200)
            self.assertEqual(int(out[:, :, 2].max()), 0)

        # RGBA NumPy preserves alpha channel
        rgba = np.full((64, 64, 4), 128, dtype=np.uint8)
        rgba[:, :, 3] = 77
        out_rgba = graphics.draw(rgba, [[10, 10, 40, 40]], labels=["dog"], scores=[0.7])
        self.assertEqual(out_rgba.shape, (64, 64, 4))
        self.assertTrue(np.all(out_rgba[:, :, 3] == 77))

        # Grayscale 2D NumPy and PIL "L"
        gray_np = np.full((64, 64), 100, dtype=np.uint8)
        out_gray_np = graphics.draw(gray_np, [[8, 8, 40, 40]], labels=["cat"])
        self.assertEqual(out_gray_np.shape, (64, 64, 3))
        gray_pil = Image.new("L", (64, 64), color=100)
        out_gray_pil = graphics.draw(gray_pil, [[8, 8, 40, 40]], labels=["cat"])
        self.assertIsInstance(out_gray_pil, Image.Image)

        # LazyImage input & media export compatibility
        with tempfile.TemporaryDirectory() as directory:
            from klygo import media
            src_path = files.path(directory) / "src.png"
            out_path = files.path(directory) / "annotated.png"
            Image.new("RGB", (96, 96), color=(250, 250, 250)).save(src_path)
            frames = media.load(src_path, verbose=False)
            lazy_out = graphics.draw(frames[0], [[10, 15, 60, 70]], labels=["box"], scores=[0.99])
            self.assertIsInstance(lazy_out, Image.Image)
            media.save(out_path, lazy_out, verbose=False)
            self.assertTrue(out_path.exists())

    def test_draw_empty_overlapping_boundaries_and_custom_params(self):
        img = np.full((80, 100, 3), 245, dtype=np.uint8)
        # Empty detections returns unmodified copy
        empty_out = graphics.draw(img, [])
        self.assertTrue(np.array_equal(empty_out, img))
        self.assertIsNot(empty_out, img)

        # Overlapping boxes near top boundary
        boxes = [[2, 2, 50, 50], [2, 2, 55, 55], [4, 4, 60, 60]]
        out = graphics.draw(
            img,
            boxes,
            labels=["a", "b", "c"],
            scores=[0.91, 0.82, 0.73],
            line_width=3,
            font_size=14,
            text_color=(10, 20, 30),
        )
        self.assertEqual(out.shape, img.shape)
        self.assertTrue(np.all(img == 245))

    def test_draw_small_boxes_prefer_outside_badges(self):
        draw_mod = importlib.import_module("klygo.graphics.draw_bboxes")
        occupied = []
        # Tiny box 1 near right edge: badge goes above box
        x1, y1 = draw_mod._find_badge_position((260, 100, 276, 112), 70, 20, 300, 200, occupied)
        self.assertLessEqual(y1 + 20, 100)
        occupied.append([x1, y1, x1 + 70, y1 + 20])
        # Tiny box 2 stacked right below: outside_top collides with badge 1,
        # so it should go outside_bottom (y2 >= 126) instead of covering box 2 (114..126)
        _, y2 = draw_mod._find_badge_position((260, 114, 276, 126), 70, 20, 300, 200, occupied)
        self.assertGreaterEqual(y2, 126)

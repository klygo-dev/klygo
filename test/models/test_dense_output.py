"""Check dense outputs against the original expand-then-validate path."""
import unittest

import numpy as np

from klygo.models.detection.hooks import DenseDetectionOutput, DetectionOutput
from klygo.models.detection.results import Detections, build_detections


class DenseOutputTests(unittest.TestCase):
    def test_dense_parity_and_ownership(self):
        images = np.zeros((2, 24, 48, 3), dtype=np.uint8)
        dense = np.random.default_rng(7).random((2, 845, 24), dtype=np.float32)
        dense[:, :, 2:4] += 1
        dense[0, 0, 2] = dense[0, 0, 0]
        dense[1, 0, 4] = 0
        names = [str(i) for i in range(20)]
        records = DetectionOutput().format([
            dict(boxes=np.repeat(row[:, :4] * [48, 24, 48, 24], 20, axis=0),
                 scores=row[:, 4:].flatten(), labels=list(range(20)) * 845)
            for row in dense
        ], names=names)
        for packed in (False, True):
            expected = build_detections(images, records, names=names)
            actual = Detections(DenseDetectionOutput()(images, dense, names=names), packed=packed)
            self.assertEqual(len(actual), 2)
            for a, b in zip(actual, expected):
                self.assertEqual(a._labels, b._labels)
                for attr in ("_xyxy", "_scores", "_class_ids", "_uids"):
                    np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
                    self.assertFalse(np.shares_memory(getattr(a, attr), dense))
            if packed:
                np.testing.assert_array_equal(actual._packed_store.label_codes,
                                              np.concatenate([f._class_ids for f in expected]))

    def test_cycle_fallback(self):
        hook = DenseDetectionOutput(normalized=False)
        data = np.tile([0, 0, 1, 1, .1, .2], (1, 160, 1))
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        frame = hook(image, data, names=["a", "b"])[0]
        self.assertEqual(frame._dense_labels(), ["a", "b"])
        frame._class_ids[-1] = 0
        self.assertIsNone(frame._dense_labels())
        frame._class_ids[-1] = 1
        frame._labels[-1] = "a"
        self.assertIsNone(frame._dense_labels())
        self.assertIsNone(hook(image, data, names=["a", "a"])[0]._dense_labels())
        self.assertEqual(len(hook(image, data[:, :0], names=["a", "b"])[0]), 0)
        data[0, 0, 4] = np.nan
        with self.assertRaises(ValueError):
            hook(image, data, names=["a", "b"])

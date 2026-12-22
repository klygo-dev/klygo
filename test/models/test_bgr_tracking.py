"""Array and external tracker contracts for managed detections."""
import unittest

import numpy as np
from PIL import Image

from klygo import media
from klygo.models.detection.results import Box, Detection, Detections


class FrameTests(unittest.TestCase):
    def test_packed_registry_invalidates_on_same_size_mutation(self):
        from types import SimpleNamespace
        from klygo.models.detection._hooks_outputs import _packed_yolo_frames
        source = media.LazyImage(np.zeros((5, 5, 3), np.uint8))
        names = {0: "cat"}
        cache = {}
        with media.batches([source]) as batches:
            item = next(batches)
            binding = (item.sources, item.records, cache)
            for length in (1, 16, 17, 300):
                data = np.tile(np.array([[0, 0, 4, 4, .5, 0]], np.float32), (length, 1))
                result = SimpleNamespace(names=names, boxes=SimpleNamespace(data=data))
                for label in ("cat", "dog", "dog"):
                    names[0] = label
                    frame, = _packed_yolo_frames(item.data, [result], names, {}, binding)
                    self.assertEqual(frame.labels, [label] * length)
                    frame._registry[0] = "edited"
                for invalid in (np.nan, np.inf, -1, .5, 2**31):
                    data[0, 5] = invalid
                    with self.assertRaisesRegex(ValueError, "class IDs"):
                        _packed_yolo_frames(item.data, [result], names, {}, binding)

    def test_processor_color_stride_and_alpha(self):
        from klygo.models.detection._hooks_inputs import _images
        from klygo.media._pixels import _tag
        rgb = np.array([[[255, 0, 0, 100], [0, 0, 255, 200]]], np.uint8)
        rgba = _tag(rgb[:, ::-1], "RGBA")
        for target, pixel in (("RGB", [0, 0, 255]), ("BGR", [255, 0, 0])):
            result, = _images([rgba], target_color=target)
            self.assertTrue(result.flags.c_contiguous)
            np.testing.assert_array_equal(result[0, 0], pixel)
        with self.assertRaises(ValueError):
            _images([np.zeros((0, 1), np.uint8)])

    def test_direct_yolo_source_scope(self):
        from types import SimpleNamespace
        from klygo.models.detection._hooks_outputs import UltralyticsDetectionOutput, _yolo_batch
        from test.models.test_prediction_session import SessionDetector

        class Direct(SessionDetector):
            _direct_output_hook = UltralyticsDetectionOutput

            def forward(self, images, prompt=None, native=False):
                if self.fail:
                    raise ValueError("probe failure")
                boxes = SimpleNamespace(data=np.array([[0, 0, 2, 2, .75, 0]], np.float32))
                results = [SimpleNamespace(boxes=boxes, names=self.names) for _ in images]
                frames = self.output_hook(images, results, names=self.names)
                self.bound = [frame._source for frame in frames]
                return frames

        detector = Direct()
        detector.names = {0: "bus"}
        detector.output_hook = UltralyticsDetectionOutput()
        images = [np.zeros((4, 6, 3), np.uint8)] * 2
        frames = detector.predict(images, batch=2, verbose=False)
        for index, frame in enumerate(frames):
            self.assertIs(frame._source, detector.bound[index])
            self.assertEqual(frame.image_size, (6, 4))
            self.assertEqual(frame.frame_index, index)
        self.assertIsNone(_yolo_batch.get())
        detector.fail = True
        with self.assertRaisesRegex(ValueError, "probe failure"):
            detector.predict(images, verbose=False)
        self.assertIsNone(_yolo_batch.get())

    def test_packed_yolo_final_cast_and_ownership(self):
        import torch
        from types import SimpleNamespace
        from klygo.models.detection.hooks import UltralyticsDetectionOutput
        hook = UltralyticsDetectionOutput()
        image = np.zeros((12, 12, 3), np.uint8)
        names = {1: "cat"}
        for dtype in (np.float16, np.float32, np.float64):
            for convert in (np.asarray, torch.as_tensor):
                rows = convert(np.array([[1, 2, 7, 8, .75, 1]], dtype))
                result = SimpleNamespace(boxes=SimpleNamespace(data=rows), names=names)
                frame, = hook([image], [result], names=names)
                rows[0, 0] = 10
                self.assertEqual(frame.xyxy.dtype, np.float64)
                self.assertEqual(frame.scores.dtype, np.float64)
                np.testing.assert_array_equal(frame.boxes, [[1, 2, 7, 8, .75, 1]])
                rows[0, 0] = 1
                rows[0, 5] = 1.5
                with self.assertRaisesRegex(ValueError, "integers"):
                    hook([image], [result], names=names)

    def test_benchmark_targets_round_trip_as_json(self):
        import json
        from klygo.models._benchmark_data import _encode_targets, _labeled

        image = np.zeros((4, 6, 3), np.uint8)
        truth = Detections([Detection([Box((0, 0, 6, 4), label="bus")], source=image)])
        data = json.loads(json.dumps(_encode_targets(truth)))
        self.assertEqual(data["_benchmark_targets"][0]["boxes"], [[0, 0, 6, 4]])
        decoded = _labeled(data, [image])
        np.testing.assert_array_equal(decoded[0].xyxy, truth[0].xyxy)
        np.testing.assert_array_equal(decoded[0].class_ids, truth[0].class_ids)

    def test_external_selection_and_atomic_updates(self):
        from unittest.mock import Mock
        from examples.outputs.external_tracks import attach_external_tracks

        frame = Detection([Box((i, 0, i+2, 3), label="bus") for i in range(3)],
                          source=np.zeros((4, 6, 3), np.uint8))
        tracker = Mock()
        row = [0, 0, 2, 3, 52, .9, 0, 1]
        tracker.update.return_value = [row, row[:-1] + [-1]]
        attach_external_tracks(frame, tracker, [2, 0])
        self.assertEqual(frame.track_ids, [52, None, None])
        for bad in (row, row[:-1], row[:-1] + [1.5], row[:-1] + [2]):
            tracker.update.return_value = [row, bad]
            with self.assertRaises((ValueError, IndexError)):
                attach_external_tracks(frame, tracker, [0, 2])
            self.assertEqual(frame.track_ids, [52, None, None])
        tracker.update.return_value = []
        attach_external_tracks(frame, tracker, [])
        self.assertEqual(tracker.update.call_args.args[0].shape, (0, 6))
        self.assertEqual(frame.track_ids, [None] * 3)

    def test_yolo_tracking_columns(self):
        from types import SimpleNamespace
        from klygo.models.detection.hooks import UltralyticsDetectionOutput

        class Tracked:
            data = np.array([[1, 2, 11, 22, 71, .9, 3]])
            xyxy, conf, cls = data[:, :4], data[:, 5], data[:, 6]

            def __len__(self):
                return len(self.data)

        hook = UltralyticsDetectionOutput()
        image = np.zeros((24, 16, 3), np.uint8)
        result = SimpleNamespace(boxes=Tracked(), names={3: "bus"})
        frame, = hook([image], [result], names=result.names)
        np.testing.assert_allclose(frame.boxes, [[1, 2, 11, 22, .9, 3]])
        self.assertEqual(frame.track_ids, [None])
        del Tracked.conf
        with self.assertRaisesRegex(ValueError, r"shape.*7"):
            hook([image], [result], names=result.names)

    def test_tracking(self):
        frame = Detection([Box((0, 0, 6, 4), label="person", score=.5)],
                          source=np.zeros((4, 6, 3), dtype=np.uint8))
        box = frame[0]
        frame.track_ids = np.array([9])
        self.assertEqual(box.track_id, 9)
        box.track_id = "a"
        self.assertEqual(frame.track_ids, ["a"])
        with self.assertRaises(ValueError):
            frame.track_ids = []
        with self.assertRaises(TypeError):
            frame.track_ids = [True]
        self.assertEqual(frame.track_ids, ["a"])
        np.testing.assert_allclose(frame.boxes, [[0, 0, 6, 4, .5, 0]])
        np.testing.assert_allclose(frame.xywhn, [[.5, .5, 1, 1]])
        np.testing.assert_allclose(frame.xyxyn, [[0, 0, 1, 1]])
        self.assertEqual(frame.to_dict()["boxes"][0]["track_id"], "a")
        packed = Detections([frame], packed=True)
        self.assertEqual(packed[0].track_ids, ["a"])
        packed[0].track_ids = [None]
        self.assertEqual(packed[0][0].track_id, None)

    def test_empty_bgr(self):
        frame = Detection(source=Image.new("RGB", (8, 4), "red"))
        self.assertEqual(frame.boxes.shape, (0, 6))
        frame.track_ids = []
        np.testing.assert_array_equal(frame.image[0, 0], [0, 0, 255])
        np.testing.assert_array_equal(frame.plot()[0, 0], [0, 0, 255])
        self.assertIsInstance(frame.plot(format="pil"), Image.Image)

    def test_retained_batches(self):
        inputs = [np.full((4, 5, 3), i, np.uint8) for i in range(9)]
        for batch in (1, 4):
            for prefetch in (0, 2):
                with media.batches(inputs, batch=batch, prefetch=prefetch, workers=3) as it:
                    rows = [x for part in it for x in part.data]
                self.assertEqual([int(x[0, 0, 0]) for x in rows], list(range(9)))

    def test_prefetch_error_and_early_stop(self):
        def inputs():
            yield np.zeros((4, 5, 3), dtype=np.uint8)
            raise RuntimeError("reader failed")
        with media.batches(inputs(), batch=1, prefetch=1) as batches:
            self.assertEqual(len(next(batches)), 1)
            with self.assertRaisesRegex(RuntimeError, "reader failed"):
                next(batches)
        with media.batches([np.zeros((4, 5, 3), np.uint8)] * 10,
                           batch=1, prefetch=1) as batches:
            next(batches)
        self.assertTrue(batches._closed)

    def test_yolo_external_hook(self):
        from types import SimpleNamespace
        from klygo.models.detection.hooks import UltralyticsDetectionOutput
        hook = UltralyticsDetectionOutput()
        for n in (0, 1):
            image = np.zeros((10, 10, 3), np.uint8)
            rows = np.array([[1, 2, 7, 9, .8, 2]], np.float32)[:n]
            result = SimpleNamespace(boxes=SimpleNamespace(data=rows), names={2: "car"})
            frame, = hook([image], [result], names=result.names)
            np.testing.assert_allclose(frame.boxes, rows)
            self.assertIs(hook(None, result, native=True), result)
            with self.assertRaises(ValueError):
                hook(None, [result], names=result.names)

"""Flat native outputs and shared prediction lifecycle."""

from contextlib import contextmanager
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import media, models
from klygo.models.detection import results
from klygo.models.detection._inference import UnsupportedInference


class PayloadDetector(models.Detector):
    def __init__(self, payload=None):
        super().__init__(backend="Custom", model_id="mode-test")
        self.payload = payload
        self.calls = []
        self.fail = False

    def forward(self, images, prompt=None, native=False, **kwargs):
        self.calls.append((images, prompt, native, kwargs))
        if self.fail:
            self.names = {99: "failed"}
            raise RuntimeError("inference failed")
        if native:
            return self.payload if self.payload is not None else list(images)
        return [{"boxes": []} for _ in images]


class TestInferenceModes(unittest.TestCase):
    def setUp(self):
        self.events = []
        batches = media.batches

        @contextmanager
        def tracked_batches(*args, **kwargs):
            self.events.append("open")
            try:
                with batches(*args, **kwargs) as iterator:
                    yield iterator
            finally:
                self.events.append("close")

        tracking = patch.object(media, "batches", tracked_batches)
        tracking.start()
        self.addCleanup(tracking.stop)
        self.images = [Image.new("RGB", (12, 8)) for _ in range(5)]

    def test_removed_options_fail_before_opening_sources(self):
        model = PayloadDetector()
        with patch.object(media, "load") as load:
            for options in (
                {"mode": "raw"}, {"mode": "hybrid"}, {"mode": "managed"},
                {"mode": "native"}, {"mode": "unknown"}, {"raw": False},
                {"hybrid": True}, {"vid_stride": 1}, {"model_stream": True},
            ):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "Removed predict"):
                    model.predict(self.images, **options)
            load.assert_not_called()
        self.assertEqual(model.calls, [])

    def test_flat_native_payload_identity(self):
        payload = [object(), object()]
        for stream in (False, True):
            model = PayloadDetector(payload)
            out = list(model.predict(self.images[:2], native=True, batch=2, stream=stream, verbose=False))
            self.assertEqual(len(out), 2)
            for actual, expected in zip(out, payload, strict=True):
                self.assertIs(actual, expected)

    def test_native_empty_source_has_no_forward_call(self):
        model = PayloadDetector()
        self.assertEqual(model.predict([], native=True, verbose=False), [])
        self.assertEqual(model.calls, [])

    def test_flat_order_and_partial_final_batch(self):
        images = [Image.new("RGB", (12, 8), (n, 0, 0)) for n in range(5)]
        for stream in (False, True):
            for batch in (1, 2, 5, 8):
                model = PayloadDetector()
                items = list(model.predict(images, native=True, batch=batch, stream=stream, verbose=False))
                self.assertEqual([int(item[0, 0, 2]) for item in items], list(range(5)))
                self.assertEqual([len(call[0]) for call in model.calls],
                                 [len(images[i:i + batch]) for i in range(0, 5, batch)])

    def test_native_and_managed_use_same_prepared_inputs_and_order(self):
        model = PayloadDetector()
        for native in (True, False):
            result = model.predict(self.images, native=native, batch=2, sample_rate=2,
                                   max_frames=2, workers=0, verbose=False)
            if not native:
                self.assertIsInstance(result, results.Detections)
                self.assertEqual([frame.frame_index for frame in result], [0, 2])
        first, second = model.calls
        self.assertEqual(len(first[0]), 2)
        for a, b in zip(first[0], second[0], strict=True):
            np.testing.assert_array_equal(a, b)
        self.assertEqual((first[2], second[2]), (True, False))

    def test_native_stream_is_lazy_and_closes_one_session_early(self):
        model = PayloadDetector()
        stream = model.predict(self.images, native=True, stream=True, batch=2, verbose=False)
        self.assertEqual(model.calls, [])
        next(stream)
        self.assertEqual(len(model.calls), 1)
        stream.close()
        stream.close()
        self.assertEqual(self.events, ["open", "close"])

    def test_native_stream_preserves_payload_generators(self):
        payload = iter([1, 2])
        model = PayloadDetector([payload])
        stream = model.predict(self.images[:1], native=True, stream=True, verbose=False)
        self.assertIs(next(stream), payload)
        self.assertEqual(list(payload), [1, 2])
        self.assertEqual(list(stream), [])
        self.assertEqual(self.events, ["open", "close"])

    def test_successive_modes_never_leak_native_flag(self):
        model = PayloadDetector()
        model.predict_native(self.images[:1], verbose=False)
        model.predict(self.images[:1], native=True, verbose=False)
        managed = model.predict(self.images[:1], verbose=False)
        self.assertIsInstance(managed, results.Detections)
        self.assertEqual([call[2] for call in model.calls], [True, True, False])
        self.assertNotIn("native", model.predict_config)

    def test_errors_restore_state_and_close_session_in_every_mode(self):
        for native in (False, True):
            for stream in (False, True):
                with self.subTest(native=native, stream=stream):
                    model = PayloadDetector()
                    model.names = {0: "person"}
                    before = model.predict_config
                    self.events.clear()
                    model.fail = True
                    with self.assertRaisesRegex(RuntimeError, "inference failed"):
                        output = model.predict(self.images, native=native, stream=stream, verbose=False)
                        if stream:
                            next(iter(output))
                    self.assertEqual(model.names, {0: "person"})
                    self.assertEqual(model.predict_config, before)
                    self.assertEqual(self.events, ["open", "close"])
                    self.assertIsNone(model._active_stream)

    def test_invalid_packed_combinations_before_forward(self):
        model = PayloadDetector()
        for options in (dict(native=True), dict(stream=True), dict(native=True, stream=True)):
            with self.assertRaises(UnsupportedInference):
                model.predict(self.images, packed=True, **options)
        self.assertEqual(model.calls, [])

    def test_prebatched_inputs_are_rejected(self):
        model = PayloadDetector()
        for source in ([self.images[:1], []], [self.images], [[self.images]]):
            with self.assertRaises(TypeError):
                model.predict(source, native=True, verbose=False)
        self.assertEqual(model.calls, [])

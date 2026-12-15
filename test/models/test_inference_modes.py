"""Raw source identity, native batch payloads and shared prediction lifecycle."""

from contextlib import contextmanager
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import files, models
from klygo.models.detection import results
from klygo.models.detection.hooks import ClassPrompt, UltralyticsDetectionOutput
from klygo.models.detection._inference import UnsupportedInference


class PayloadDetector(models.Detector):
    def _validate_backend_source(self, source, mode):
        pass

    def __init__(self, payload=None):
        super().__init__(backend="Custom", model_id="mode-test")
        self.payload = payload
        self.calls = []
        self.events = []
        self.fail = False

    @contextmanager
    def _prediction_session(self, options):
        self.events.append("open")
        try:
            yield self.forward
        finally:
            self.events.append("close")

    def forward(self, images, prompt=None, native=False, **kwargs):
        self.calls.append((images, prompt, native, kwargs))
        if self.fail:
            self.names = {99: "failed"}
            raise RuntimeError("inference failed")
        if native:
            return self.payload
        return [{"boxes": []} for _ in images]


class TestInferenceModes(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new("RGB", (12, 8)) for _ in range(5)]

    def test_raw_preserves_original_sources_and_payload_identity(self):
        sources = [
            object(),
            "image.jpg",
            self.images[0],
            self.images,
            np.zeros((2, 3)),
            {"pixels": object()},
        ]
        payloads = [
            object(),
            {"boxes": object()},
            [object()],
            np.ones((2, 3)),
            iter([object()]),
            None,
        ]
        for source, payload in zip(sources, payloads):
            with self.subTest(source=type(source), payload=type(payload)):
                model = PayloadDetector(payload)
                with (
                    patch(
                        "klygo.models.detection.base.utils.resolve_images"
                    ) as resolve,
                    patch("klygo.models.detection.base._prepared_batches") as batches,
                    patch(
                        "klygo.models.detection.base._materialize_model_images"
                    ) as materialize,
                ):
                    self.assertIs(
                        model.predict(source, mode="raw", verbose=False), payload
                    )
                resolve.assert_not_called()
                batches.assert_not_called()
                materialize.assert_not_called()
                self.assertIs(model.calls[0][0], source)
                self.assertTrue(model.calls[0][2])
                self.assertNotIn("raw", model.calls[0][3])
                self.assertEqual(model.events, ["open", "close"])

    def test_raw_does_not_consume_generator_payload(self):
        seen = []

        def generate():
            seen.append(True)
            yield 123

        payload = generate()
        model = PayloadDetector(payload)
        self.assertIs(model.predict(object(), mode="raw", verbose=False), payload)
        self.assertEqual(seen, [])
        self.assertEqual(list(payload), [123])

    def test_native_batch_container_preserves_every_payload(self):
        for payload in ({"logits": object()}, np.zeros((7, 2)), [object()], None):
            model = PayloadDetector(payload)
            result = model.predict(
                self.images, mode="native", batch=2, workers=0, verbose=False
            )
            self.assertEqual(len(result), 3)
            self.assertTrue(all(item is payload for item in result))
            self.assertEqual([len(call[0]) for call in model.calls], [2, 2, 1])
            self.assertTrue(all(call[2] for call in model.calls))
            self.assertEqual(model.events, ["open", "close"])
            single = model.predict(self.images, mode="native", batch=5, verbose=False)
            self.assertIs(single, payload)

    def test_native_empty_source_has_no_forward_call(self):
        model = PayloadDetector(object())
        self.assertEqual(model.predict([], mode="native", verbose=False), [])
        self.assertEqual(model.calls, [])

    def test_native_and_managed_use_same_prepared_inputs_and_order(self):
        model = PayloadDetector(object())
        for native in (True, False):
            result = model.predict(
                self.images,
                mode="native" if native else "managed",
                batch=2,
                workers=2,
                prefetch=2,
                vid_stride=2,
                max_frames=2,
                verbose=False,
            )
            if not native:
                self.assertIsInstance(result, results.Detections)
                self.assertEqual([frame.frame_index for frame in result], [0, 2])
        first, second = model.calls
        self.assertEqual(
            [image.size for image in first[0]], [image.size for image in second[0]]
        )
        self.assertEqual(len(first[0]), 2)
        self.assertEqual((first[2], second[2]), (True, False))

    def test_native_stream_is_lazy_and_closes_one_session_early(self):
        payload = {"many_queries": np.zeros((27, 4))}
        model = PayloadDetector(payload)
        stream = model.predict(
            self.images, mode="native", stream=True, batch=2, workers=0, verbose=False
        )
        self.assertEqual(model.calls, [])
        self.assertIs(next(stream), payload)
        self.assertEqual(len(model.calls), 1)
        stream.close()
        self.assertEqual(model.events, ["open", "close"])

    def test_native_stream_closes_source_iterator_on_early_close(self):
        closed = []

        def source():
            try:
                yield from self.images
            finally:
                closed.append(True)

        model = PayloadDetector(object())
        stream = model.predict(
            source(), mode="native", stream=True, workers=0, verbose=False
        )
        next(stream)
        stream.close()
        self.assertEqual(closed, [True])

    def test_raw_preserves_torch_tensor_device_dtype_and_grad(self):
        import torch

        source = torch.ones((1, 3, 8, 8), dtype=torch.float64, requires_grad=True)
        model = PayloadDetector(source)
        self.assertIs(model.predict(source, mode="raw", verbose=False), source)
        self.assertIs(model.calls[0][0], source)
        self.assertTrue(source.requires_grad)
        self.assertEqual(source.dtype, torch.float64)

    def test_native_stream_preserves_payload_generators(self):
        payload = iter([1, 2])
        model = PayloadDetector(payload)
        stream = model.predict(self.images[:1], mode="native", stream=True, verbose=False)
        self.assertIs(next(stream), payload)
        self.assertEqual(list(payload), [1, 2])
        self.assertEqual(list(stream), [])
        self.assertEqual(model.events, ["open", "close"])

    def test_successive_modes_never_leak_native_flag(self):
        model = PayloadDetector(object())
        model.predict(self.images, mode="raw", verbose=False)
        model.predict(self.images[:1], mode="native", verbose=False)
        managed = model.predict(self.images[:1], verbose=False)
        self.assertIsInstance(managed, results.Detections)
        self.assertEqual([call[2] for call in model.calls], [True, True, False])
        self.assertNotIn("raw", model.predict_config)
        self.assertNotIn("native", model.predict_config)

    def test_errors_restore_state_and_close_session_in_every_mode(self):
        for controls in (
            {"mode": "raw"},
            {"mode": "native"},
            {"mode": "native", "stream": True},
            {},
        ):
            with self.subTest(controls=controls):
                model = PayloadDetector(object())
                model.names = {0: "person"}
                before = model.predict_config
                model.fail = True
                with self.assertRaisesRegex(RuntimeError, "inference failed"):
                    output = model.predict(self.images, verbose=False, **controls)
                    if controls.get("stream"):
                        next(output)
                self.assertEqual(model.names, {0: "person"})
                self.assertEqual(model.predict_config, before)
                self.assertEqual(model.events, ["open", "close"])

    def test_rejects_invalid_mode_combinations_before_forward(self):
        model = PayloadDetector()
        invalid = [
            dict(mode="unknown"), dict(mode="raw", workers=1),
            dict(mode="hybrid", prefetch=1), dict(mode="raw", vid_stride=1),
            dict(mode="raw", max_frames=None), dict(mode="raw", indexed=False),
            dict(sample_rate=1, vid_stride=1), dict(stream=True, indexed=True),
            dict(raw=True), dict(model_stream=False),
        ]
        unsupported = [
            dict(mode="raw", stream=True), dict(mode="native", packed=True),
            dict(stream=True, packed=True), dict(mode="raw", batch=1),
            dict(mode="raw", packed=True), dict(mode="hybrid"),
        ]
        for options in invalid:
            with self.subTest(options=options), self.assertRaises(ValueError):
                model.predict(self.images, verbose=False, **options)
        for options in unsupported:
            with self.subTest(options=options), self.assertRaises(UnsupportedInference):
                model.predict(self.images, verbose=False, **options)
        self.assertEqual(model.calls, [])

    def test_native_predict_wrapper_can_build_hybrid_frames_in_forward(self):
        calls = []
        payload = [{"boxes": [], "scores": [], "labels": []}] * len(self.images)

        class BackendDetector(models.Detector):
            native_source = True
            _supports_hybrid = True

            def forward(self, images, prompt=None, native=False, **kwargs):
                calls.append((images, native))
                return payload if native else results.build_detections(images, payload)

        detector = BackendDetector(backend="Custom", model_id="native-predict-fixture")
        with patch("klygo.media.load", side_effect=AssertionError("reader")):
            frames = detector.predict(self.images, mode="hybrid", verbose=False)
            raw = detector.predict(self.images, mode="raw", verbose=False)
        self.assertEqual(len(frames), len(self.images))
        self.assertIs(calls[0][0], self.images)
        self.assertFalse(calls[0][1])
        self.assertIs(raw, payload)
        self.assertTrue(calls[1][1])
        self.assertEqual(len(calls), 2)

    def test_hybrid_decodes_original_results_without_opening_klygo_reader(self):
        events = []

        class BackendDetector(models.Detector):
            native_source = True
            _supports_hybrid = True
            _supports_backend_stream = True
            _supports_backend_batch = True

            def forward(self, images, prompt=None, native=False, stream=False, **kwargs):
                self.prompt_hook(prompt, names=self.names)
                if not native:
                    records = [{"boxes": [[1, 1, 4, 5]], "class_ids": [3],
                                "labels": ["dog"], "scores": [0.9]} for _ in images]
                    return results.build_detections(images, records, names=self.names)
                events.append(("backend", images))
                row = SimpleNamespace(
                    orig_img=np.zeros((8, 12, 3), dtype=np.uint8),
                    orig_shape=(8, 12), path=str(images), names=self.names,
                    boxes=SimpleNamespace(orig_shape=(8, 12)),
                )
                row.boxes = MockBoxes()

                def emit():
                    try:
                        yield row
                        yield row
                    finally:
                        events.append("closed")

                return emit() if stream else [row]

        class MockBoxes:
            orig_shape = (8, 12)
            data = np.asarray([[1, 1, 4, 5, 0.9, 3]])

            def __len__(self):
                return 1

        model = BackendDetector(backend="Custom", model_id="hybrid-fixture")
        model.names = {3: "dog"}
        model.output_hook = UltralyticsDetectionOutput()
        model.prompt_hook = ClassPrompt()
        with TemporaryDirectory() as temporary:
            path = files.path(temporary) / "image.png"
            self.images[0].save(path)
            implicit = model.predict(path, prompt="dog", verbose=False)
            managed = model.predict(path, mode="managed", verbose=False)
            with patch("klygo.models.detection.base.utils.resolve_images") as reader:
                hybrid = model.predict(path, mode="hybrid", packed=True, verbose=False)
                stream = model.predict(path, mode="hybrid", stream=True, verbose=False)
                with patch.object(model.output_hook, "format", wraps=model.output_hook.format) as decoder:
                    first = next(iter(stream))
                    decoder.assert_called_once()
                stream.close()
                reader.assert_not_called()
            self.assertTrue(hybrid.is_packed)
            for actual in (implicit[0], hybrid[0], first):
                self.assertEqual(actual.identity, managed[0].identity)
                self.assertEqual(actual.image_size, (12, 8))
                np.testing.assert_allclose(actual.boxes, managed[0].boxes)
                self.assertEqual(actual.names, {3: "dog"})
            self.assertIs(events[0][1], path)
            self.assertEqual(events[-1], "closed")

            with patch.object(model, "forward", return_value=[SimpleNamespace()]):
                with self.assertRaisesRegex(ValueError, "lacks original pixels"):
                    model.predict(path, mode="hybrid", verbose=False)

    def test_prebatched_list_of_lists_in_raw_and_hybrid_and_nesting_guards(self):
        class MockBoxes:
            def __init__(self, shape):
                self.orig_shape = shape
                self.data = np.asarray([[1, 1, 4, 5, 0.9, 0]])

            def __len__(self):
                return 1

        class HybridBatchDetector(models.Detector):
            native_source = True
            _supports_hybrid = True
            _supports_backend_stream = True
            _supports_backend_batch = True

            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.batch_calls = []

            def forward(self, images, prompt=None, native=False, stream=False, **kwargs):
                self.batch_calls.append(images)
                out = []
                for idx, img in enumerate(images):
                    arr = np.asarray(img)[:, :, ::-1].copy()
                    out.append(SimpleNamespace(
                        orig_img=arr,
                        orig_shape=arr.shape[:2],
                        names=self.names,
                        path=f"mem_{idx}.png",
                        boxes=MockBoxes(arr.shape[:2]),
                    ))
                return iter(out) if stream else out

        model = HybridBatchDetector(backend="Custom", model_id="prebatched-fixture")
        model.names = {0: "dog"}
        model.output_hook = UltralyticsDetectionOutput()
        model.prompt_hook = ClassPrompt()
        batches = [self.images[:2], self.images[2:4]]

        raw_out = model.predict(batches, mode="raw", verbose=False)
        self.assertEqual(len(raw_out), 2)
        self.assertEqual([len(b) for b in model.batch_calls], [2, 2])

        model.batch_calls.clear()
        hybrid_out = model.predict(batches, mode="hybrid", packed=True, verbose=False)
        self.assertEqual(len(hybrid_out), 4)
        self.assertEqual([len(b) for b in model.batch_calls], [2, 2])

        model.batch_calls.clear()
        stream_out = list(model.predict(batches, mode="hybrid", stream=True, verbose=False))
        self.assertEqual(len(stream_out), 4)

        from klygo.models.detection._inference import UnsupportedInference
        from klygo.models.errors import InvalidConfigError

        with self.assertRaises((InvalidConfigError, UnsupportedInference)):
            model.predict([batches], mode="raw", verbose=False)
        with self.assertRaises((InvalidConfigError, UnsupportedInference)):
            model.predict([self.images[:1], []], mode="raw", verbose=False)

    def test_ultralytics_hybrid_supports_capture_and_stream_sources(self):
        class MockBoxes:
            orig_shape = (8, 12)
            data = np.asarray([[1, 1, 5, 6, 0.88, 0]])

            def __len__(self):
                return 1

        class CaptureHybridDetector(models.Detector):
            native_source = True
            _supports_hybrid = True
            _supports_backend_stream = True
            _supports_backend_batch = True

            def forward(self, images, prompt=None, native=False, stream=False, **kwargs):
                arr = np.zeros((8, 12, 3), dtype=np.uint8)
                yield SimpleNamespace(
                    orig_img=arr,
                    orig_shape=(8, 12),
                    names=self.names,
                    path=str(images),
                    boxes=MockBoxes(),
                )

        model = CaptureHybridDetector(backend="Custom", model_id="capture-hybrid")
        model.names = {0: "person"}
        model.output_hook = UltralyticsDetectionOutput()
        model.prompt_hook = ClassPrompt()
        cam_first = next(iter(model.predict(0, mode="hybrid", stream=True, verbose=False)))
        self.assertEqual(cam_first.labels, ["person"])
        rtsp_first = next(iter(model.predict("rtsp://example.com/live", mode="hybrid", stream=True, verbose=False)))
        self.assertEqual(rtsp_first.labels, ["person"])
        self.assertIsNone(rtsp_first.source_path)


if __name__ == "__main__":
    unittest.main()

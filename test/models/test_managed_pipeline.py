"""Ordered video preparation, bounded read-ahead, and array output parity."""

from threading import Event, current_thread
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from klygo import files, media, models, preprocessing
from klygo.media import _batches


class VideoSource:
    source_type = "video"

    def __init__(self, frames):
        self.frames = frames

    def __iter__(self):
        return iter(self.frames)


class TestManagedPipeline(unittest.TestCase):
    def test_pil_video_keeps_source_and_conversion_workers(self):
        images = [np.full((2, 3, 3), i, np.uint8) for i in range(12)]
        with patch.object(_batches, "ThreadPoolExecutor", wraps=_batches.ThreadPoolExecutor) as pool:
            batches = list(media.batches(VideoSource(images), 4, 2, 1, format="pil"))
        self.assertEqual([im.getpixel((0, 0))[0] for b in batches for im in b.data], list(range(12)))
        pool.assert_called_once_with(max_workers=2, thread_name_prefix="klygo-batch-worker")

    def test_batched_reader_is_bounded_and_exits_on_error(self):
        for fails in (True, False):
            seen = []
            def source():
                for i in range(40):
                    if fails and i == 6:
                        raise RuntimeError("reader failed")
                    seen.append(i)
                    yield np.full((2, 2, 3), i, np.uint8)

            with media.batches(source(), batch=3, workers=2, prefetch=1) as batches:
                self.assertEqual(len(next(batches)), 3)
                reader = batches._reader
                self.assertLessEqual(len(seen), 6)
                if fails:
                    self.assertEqual(len(next(batches)), 3)
                    with self.assertRaisesRegex(RuntimeError, "reader failed"):
                        next(batches)
            self.assertFalse(reader.is_alive())
            self.assertIsNone(next(batches, None))

    def test_video_direct_one_check_per_frame(self):
        from unittest.mock import Mock
        for prefetch in (0, 2):
            reader = Mock()
            reader.read_frame.side_effect = lambda i: np.full((3, 4, 3), i, np.uint8)
            images = [media.LazyImage("test.mp4", reader=reader, frame_index=i) for i in range(10)]
            with media.batches(images, 4, 3, prefetch, color="bgr") as batches:
                with patch.object(batches, "_can_direct_bgr", wraps=batches._can_direct_bgr) as check:
                    parts = list(batches)
                    self.assertEqual(check.call_count, 10)
            self.assertEqual(reader.read_frame.call_count, 10)
            self.assertEqual([r.position for part in parts for r in part.records], list(range(10)))
            self.assertEqual([int(x[0, 0, 0]) for part in parts for x in part.data], list(range(10)))

    def test_batched_prefetch_overlaps_and_preserves_worker_order(self):
        second_started = Event()
        workers = []
        original = _batches._prepare_one

        def decode(image, pos, **kwargs):
            workers.append(current_thread().name)
            if pos == 4:
                second_started.set()
            return original(image, pos, **kwargs)

        images = [np.full((2, 3, 3), i, np.uint8) for i in range(12)]
        with patch.object(_batches, "_prepare_one", side_effect=decode):
            with media.batches(VideoSource(images), 4, 1, 1) as batches:
                first = next(batches)
                self.assertEqual([r.position for r in first.records], list(range(4)))
                self.assertTrue(second_started.wait(2))
                self.assertEqual([r.position for b in batches for r in b.records], list(range(4, 12)))
        self.assertEqual(len(set(workers)), 1)

    def test_rgb_resolution_copies_once_and_keeps_input_independent(self):
        from klygo.models import utils

        for stream in (False, True):
            with self.subTest(stream=stream):
                image = Image.new("RGB", (12, 8), "red")
                with patch.object(Image.Image, "convert", side_effect=AssertionError("redundant RGB copy")):
                    resolved, _ = utils.resolve_images([image], stream=stream)
                    result = list(resolved)[0]
                result.putpixel((0, 0), (0, 0, 0))
                self.assertEqual(image.getpixel((0, 0)), (255, 0, 0))

    def test_decode_and_source_errors_propagate_and_close(self):
        for source_failure in (False, True):
            for batch, workers in ((1, 1), (1, 2), (4, 1)):
                closed = Event()

                def source():
                    try:
                        for index in range(20):
                            if index == 5 and source_failure:
                                raise ValueError("source failed")
                            yield np.zeros((2, 3, 3), np.uint8)
                    finally:
                        closed.set()

                original = _batches._prepare_one

                def decode(image, pos, **kwargs):
                    if pos == 5:
                        raise ValueError("decode failed")
                    return original(image, pos, **kwargs)

                with patch.object(_batches, "_prepare_one", side_effect=decode):
                    with self.assertRaisesRegex(ValueError, "source failed" if source_failure else "decode failed"):
                        list(media.batches(VideoSource(source()), batch, workers, 1))
                self.assertTrue(closed.is_set())

    def test_default_video_batches_keep_reads_ordered_when_closed_early(self):
        reads = []
        closed = Event()

        class Reader:
            width, height = 20, 12

            def read_frame(self, index):
                reads.append(index)
                return np.full((12, 20, 3), index, dtype=np.uint8)

        reader = Reader()

        def source():
            try:
                for index in range(100):
                    yield media.LazyImage("unused.mp4", frame_index=index, reader=reader)
            finally:
                closed.set()

        batches = media.batches(VideoSource(source()), 4, 1, 1, color="bgr")
        item = next(batches)
        part, pixels = item.sources, item.data
        batches.close()
        self.assertEqual([image.frame_index for image in part], list(range(4)))
        self.assertEqual([int(image[0, 0, 0]) for image in pixels], list(range(4)))
        self.assertEqual(reads, list(range(len(reads))))
        self.assertLessEqual(len(reads), 8)
        self.assertTrue(all(not image.is_loaded for image in part))
        self.assertTrue(closed.is_set())

    def test_closing_prefetch_stops_pending_work(self):
        started = Event()
        original = _batches._prepare_one
        images = [np.zeros((2, 2, 3), np.uint8)] * 12
        batches = media.batches(images, 4, 1, 1)
        decoded = []

        def decode(image, pos, **kwargs):
            decoded.append(pos)
            if pos == 4:
                started.set()
                self.assertTrue(batches._stopped.wait(2))
            return original(image, pos, **kwargs)

        with patch.object(_batches, "_prepare_one", side_effect=decode):
            with batches:
                self.assertEqual(len(next(batches)), 4)
                self.assertTrue(started.wait(2))
        self.assertLessEqual(len(decoded), 8)
        self.assertTrue(batches._closed)

    def test_non_rgb_resolution_still_converts_and_preserves_path(self):
        from klygo.models import utils

        for stream in (False, True):
            with self.subTest(stream=stream):
                image = Image.new("L", (12, 8), 42)
                image.path = "input.png"
                resolved, _ = utils.resolve_images([image], stream=stream)
                result = list(resolved)[0]
                materialized = media.to_pil(result, color="rgb")
                self.assertEqual(materialized.mode, "RGB")
                self.assertEqual(str(result.path), "input.png")
                self.assertEqual(materialized.getpixel((0, 0)), (42, 42, 42))

    def test_prefetch_bounds_source_consumption_and_closes_iterator(self):
        for batch, workers, prefetch in ((1, 0, 0), (1, 1, 0), (1, 1, 1), (2, 4, 2)):
            caller = current_thread().name
            seen = []
            closed = Event()

            def source():
                try:
                    for index in range(1000):
                        seen.append((index, current_thread().name))
                        yield np.full((2, 2, 3), index, np.uint8)
                finally:
                    closed.set()

            with media.batches(VideoSource(source()), batch, workers, prefetch) as batches:
                self.assertEqual([rec.position for rec in next(batches).records], list(range(batch)))
            self.assertTrue(closed.is_set())
            self.assertLessEqual(len(seen), batch * (prefetch + 1))
            self.assertTrue(all(name.startswith("klygo-batch-producer") if prefetch else name == caller
                                for _, name in seen))

    def test_single_batch_still_uses_parallel_workers(self):
        rendezvous = Event()
        original = _batches._prepare_one

        def decode(image, pos, **kwargs):
            if pos == 1:
                rendezvous.set()
            else:
                self.assertTrue(rendezvous.wait(2))
            return original(image, pos, **kwargs)

        with patch.object(_batches, "_prepare_one", side_effect=decode):
            images = [np.zeros((2, 2, 3), np.uint8)] * 2
            items = list(media.batches(images, 2, 2, 1))
            self.assertEqual([r.position for r in items[0].records], [0, 1])

    def test_video_reads_are_ordered_and_transforms_preserve_trace(self):
        with tempfile.TemporaryDirectory() as root:
            path = files.join(root, "video.mp4")
            reads = []

            class Reader:
                width, height = 20, 12

                def read_frame(self, index):
                    reads.append((index, current_thread().name))
                    return np.full((12, 20, 3), index * 10, dtype=np.uint8)

            reader = Reader()
            originals = [media.LazyImage(path, frame_index=i, reader=reader) for i in range(8)]
            images = [preprocessing.resize((10, 6))(image) for image in originals]
            batches = list(media.batches(images, 3, 4, 2, color="bgr"))
            self.assertEqual([index for index, _ in reads], list(range(8)))
            self.assertTrue(all(name.startswith("klygo-batch-producer") for _, name in reads))
            prepared = [image for part in batches for image in part.data]
            self.assertEqual([image.shape for image in prepared], [(6, 10, 3)] * 8)
            self.assertEqual([int(image[0, 0, 0]) for image in prepared], [i * 10 for i in range(8)])
            self.assertTrue(all(r.trace for b in batches for r in b.records))
            self.assertTrue(all(not image.is_loaded for image in images))

    def test_video_preparation_keeps_existing_pixel_cache(self):
        image = media.LazyImage("unused.mp4", frame_index=0)
        pixels = np.zeros((12, 20, 3), dtype=np.uint8)
        image._image = pixels
        batches = list(media.batches([image], 1, 2, 1, color="bgr"))
        self.assertIs(image._image, pixels)
        self.assertTrue(np.shares_memory(batches[0].data[0], pixels))

    def test_original_proxy_does_not_decode_video(self):
        frame = media.LazyImage("unused.mp4", frame_index=4)
        with patch.object(frame, "to_pil", side_effect=AssertionError("unexpected decode")):
            self.assertEqual(frame.original().frame_index, 4)
        self.assertIsNone(frame.reader)

    def test_video_reader_advances_nearby_samples_without_seeking(self):
        class Capture:
            def __init__(self):
                self.position = 0
                self.seeks = []

            def isOpened(self):
                return True

            def grab(self):
                self.position += 1
                return True

            def read(self):
                value = self.position
                self.position += 1
                return True, value

            def set(self, prop, value):
                self.seeks.append(value)
                self.position = value

            def release(self):
                pass

        from threading import Lock

        reader = media.VideoReader.__new__(media.VideoReader)
        reader._cap = Capture()
        reader._current_pos = 0
        reader._lock = Lock()
        reader.total_frames = 100
        self.addCleanup(reader.close)
        self.assertEqual([reader.read_frame(i) for i in (0, 3, 6)], [0, 3, 6])
        self.assertEqual(reader._cap.seeks, [])
        self.assertEqual(reader.read_frame(1), 1)
        self.assertEqual(reader._cap.seeks, [1])
        self.assertEqual(reader.read_frame(80), 80)
        self.assertEqual(reader._cap.seeks, [1, 80])
        with patch.object(reader._cap, "grab", return_value=False):
            self.assertEqual(reader.read_frame(83), 83)
        self.assertEqual(reader._cap.seeks, [1, 80, 83])

    def test_real_video_matches_synchronous_predictions_and_restoration(self):
        class Detector(models.Detector):
            def __init__(self):
                super().__init__(backend="Custom", model_id="video-test")
                self.names = {0: "object"}

            def forward(self, images, prompt=None):
                return [{"boxes": [[1, 1, 4, 4]], "scores": [.9],
                         "class_ids": [0], "labels": ["object"]} for _ in images]

        with tempfile.TemporaryDirectory() as root:
            path = files.join(root, "frames.mp4")
            media.save_video(path, [np.full((12, 20, 3), i * 10, dtype=np.uint8) for i in range(8)],
                             fps=8, overwrite=True, verbose=False)
            for stream in (False, True):
                actual = []
                for workers in (0, 4):
                    source = media.load(path, stream=stream, indexed=not stream, verbose=False)
                    source = source.transform(preprocessing.resize((10, 6))).sample(2)
                    try:
                        results = list(Detector().predict(source, batch=3,
                                                          workers=workers, prefetch=2, verbose=False))
                        for frame in results:
                            frame.restore()
                        actual.append([(frame.frame_index, frame.image_size, frame._xyxy.tolist()) for frame in results])
                        self.assertTrue(all(not frame._source.is_loaded for frame in results))
                    finally:
                        source.close()
                self.assertEqual(actual[0], actual[1])
                self.assertEqual([item[0] for item in actual[1]], [0, 2, 4, 6])
                self.assertTrue(all(item[1] == (20, 12) for item in actual[1]))

    def test_pil_inputs_match_ultralytics_bgr_conversion(self):
        pixels = np.zeros((6, 10, 3), dtype=np.uint8)
        pixels[:, :, 0] = 123
        image = Image.fromarray(pixels)
        with media.batches([image], color="bgr", contiguous=True) as batches:
            prepared = next(batches).data[0]
        np.testing.assert_array_equal(prepared, pixels[:, :, ::-1])
        self.assertTrue(prepared.flags.c_contiguous)
        np.testing.assert_array_equal(np.asarray(image), pixels)

    def test_native_array_payload_uses_fast_builder_and_owns_results(self):
        detector = models.Detector(backend="Custom", model_id="array-test")
        detector.names = {0: "object"}
        boxes = np.array([[1, 2, 8, 9]], dtype=np.float32)
        scores = np.array([0.9], dtype=np.float32)
        ids = np.array([0], dtype=np.int32)
        from klygo.models.detection import results as detect

        with patch.object(detect, "_coords", side_effect=AssertionError("slow box path")):
            frame = detector._pack_detection(
                {"boxes": boxes, "scores": scores, "labels": ["object"], "class_ids": ids},
                Image.new("RGB", (20, 20)), 0, 1.0, 1000.0,
            )
        self.assertEqual(frame.labels, ["object"])
        boxes[:] = 0
        scores[:] = 0
        np.testing.assert_array_equal(frame._xyxy, [[1, 2, 8, 9]])
        self.assertGreater(frame.scores[0], 0.8)

    def test_native_yolo_does_not_forward_loading_weights(self):
        class StubNativeDetector(models.Detector):
            def forward(self, images, prompt=None, native=False, **kwargs):
                opts = dict(self.metadata.get("model", {}))
                opts.pop("weights", None)
                return [opts for _ in images]

        detector = StubNativeDetector(metadata={"flags": {"model": True, "post": False}, "model": {"weights": "checkpoint.pt", "imgsz": 320}, "post": {}})
        options = detector.predict([Image.new("RGB", (8, 8))], native=True, verbose=False)[0]
        self.assertNotIn("weights", options)
        self.assertEqual(options["imgsz"], 320)

    def test_sized_stream_preserves_length_and_source_order(self):
        images = [Image.new("RGB", (12, 8), (i, 0, 0)) for i in range(4)]
        with media.load(images, sample_rate=2, max_frames=2, stream=True) as resolved:
            self.assertEqual(resolved.total_frames, 2)
            batches = list(media.batches(resolved, 2, 1, 1, color="bgr"))
            self.assertEqual(len(batches), 1)
            self.assertEqual([int(img[0, 0, 2]) for img in batches[0].data], [0, 2])

    def test_native_stream_is_lazy_and_stops_after_one_image(self):
        from types import SimpleNamespace

        closed = Event()
        yielded = []

        class StreamBackend:
            names = {0: "object"}

            def predict(self, source=None, stream=False, **options):
                def gen():
                    try:
                        for idx in range(len(source)):
                            yielded.append(idx)
                            yield SimpleNamespace(
                                orig_img=np.zeros((8, 8, 3), dtype=np.uint8),
                                path=None,
                                names=self.names,
                                boxes=None,
                                speed={"inference": 1.0},
                            )
                    finally:
                        closed.set()

                return gen() if stream else list(gen())

        class NativeStreamDetector(models.Detector):
            _supports_backend_stream = True

            def forward(self, images, prompt=None, native=False, stream=False, **kwargs):
                return self.model.predict(source=images, stream=stream)

        detector = NativeStreamDetector(metadata={"flags": {"model": True, "post": True}, "model": {}, "post": {"threshold": 0.25, "iou": 0.7}})
        detector.model = StreamBackend()
        detector.names = {0: "object"}
        result = detector.predict([Image.new("RGB", (8, 8))] * 3, native=True, stream=True, verbose=False)
        self.assertEqual(yielded, [])
        first = next(result)
        self.assertEqual(yielded, [0])
        self.assertEqual(first.names, {0: "object"})
        result.close()
        self.assertTrue(closed.is_set())

    def test_native_in_memory_pil_returns_raw_backend_output(self):
        from types import SimpleNamespace

        class Backend:
            names = {0: "object"}

            def predict(self, source=None, stream=False, **options):
                return [SimpleNamespace(orig_img=source[0], path="image0.jpg", names=self.names, boxes=None, speed={})]

        class NativeDetector(models.Detector):
            def forward(self, images, prompt=None, native=False, **kwargs):
                return self.model.predict(source=images)

        detector = NativeDetector(metadata={"flags": {"model": False, "post": True}, "model": {}, "post": {"threshold": 0.25, "iou": 0.7}})
        detector.model = Backend()
        detector.names = {0: "object"}
        img = Image.new("RGB", (8, 8))
        with patch.object(media, "to_pil", side_effect=AssertionError("redundant to_pil")):
            res = detector.predict([img], native=True, verbose=False)
        self.assertIsInstance(res, list)
        np.testing.assert_array_equal(res[0].orig_img, np.asarray(img)[:, :, ::-1])

    def test_clone_value_isolates_nested_metadata_and_arrays(self):
        from klygo.models import utils

        original = {"nested": {"items": [1, 2]}, "arr": np.array([3, 4])}
        cloned = utils.clone_value(original)
        cloned["nested"]["items"].append(99)
        cloned["arr"][0] = 999
        self.assertEqual(original["nested"]["items"], [1, 2])
        self.assertEqual(original["arr"].tolist(), [3, 4])


if __name__ == "__main__":
    unittest.main()

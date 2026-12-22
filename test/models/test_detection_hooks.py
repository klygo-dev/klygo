"""Unit tests for framework-neutral detection functional primitives and hooks."""

from types import SimpleNamespace
from contextlib import contextmanager
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from klygo import postprocessing as post
from klygo.models.detection.base import Detector
from klygo.models.detection.functional import (
    clip_boxes,
    convert_boxes,
    dequantize_boxes,
    filter_scores,
    normalize_prompt,
    resolve_labels,
    scale_boxes,
    validate_boxes,
)
from klygo.models.detection.hooks import (
    ClassPrompt,
    GroundingPrompt,
    InstructionPrompt,
    LocateAnythingPrompt,
    TaskPrompt,
    TextPrompt,
    BoxReferencePrompt,
)
from klygo.models.detection.hooks import (
    TorchvisionInput,
    Detectron2Input,
    MMDetectionInput,
    TFDetectionInput,
    PaddleDetectionInput,
    KerasImageInput,
)
from klygo.models.detection.hooks import (
    ConcatenatedDetectionOutput,
    DetectionOutput,
    Detectron2Output,
    GroundedDetectionOutput,
    KerasDetectionOutput,
    MMDetectionOutput,
    ScorelessDetectionOutput,
    TFDetectionOutput,
    UltralyticsDetectionOutput,
)
from klygo.models.detection.results import build_detections


class TestFunctionalPrimitives(unittest.TestCase):
    def test_convert_and_scale_and_clip_boxes(self):
        yxyx = np.array([[0.1, 0.2, 0.5, 0.8]], dtype=np.float64)
        xyxy = convert_boxes(yxyx, src_format="yxyx", dst_format="xyxy")
        np.testing.assert_allclose(xyxy, [[0.2, 0.1, 0.8, 0.5]])
        px = scale_boxes(xyxy, (100, 200), normalized=True)
        np.testing.assert_allclose(px, [[20.0, 20.0, 80.0, 100.0]])
        clipped = clip_boxes([[-10, -5, 120, 250]], (100, 200))
        np.testing.assert_allclose(clipped, [[0.0, 0.0, 100.0, 200.0]])

    def test_dequantize_and_validate_and_filter_scores(self):
        px = dequantize_boxes([[100, 200, 500, 800]], (100, 200), bins=1000)
        np.testing.assert_allclose(px, [[10.0, 40.0, 50.0, 160.0]])
        boxes, scores, cids, labels = validate_boxes(
            [[0, 0, 10, 10], [5, 5, 5, 10]],
            [0.9, 0.8],
            [0, 1],
            ["cat", "dog"],
        )
        self.assertEqual(len(boxes), 1)
        self.assertEqual(labels, ["cat"])
        boxes2, scores2, _, _ = filter_scores([[0, 0, 10, 10]], None)
        self.assertIsNone(scores2)
        self.assertEqual(len(boxes2), 1)

    def test_normalize_prompt_and_resolve_labels(self):
        self.assertEqual(normalize_prompt(" cat "), ["cat"])
        labels, cids = resolve_labels([0, "dog"], names={0: "cat", 1: "dog"})
        self.assertEqual(labels, ["cat", "dog"])
        self.assertEqual(cids, [0, 1])


class TestPromptHooks(unittest.TestCase):
    def test_locate_anything_normalizes_labels_and_rejects_control_tokens(self):
        hook = LocateAnythingPrompt()
        self.assertEqual(hook([" DOG. ", "Cat", "dog"]), ["dog", "cat"])
        self.assertEqual(
            hook.format("dog"),
            "Locate all the instances that matches the following description: dog.",
        )
        for prompt in (None, [], "<box>"):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                hook(prompt)

    def test_prepare_returns_prompt_only_names_before_model_prompt(self):
        prompt = " DOG. cat, dog "
        names = {0: "dog", 1: "cat"}
        self.assertEqual(TextPrompt().prepare(prompt), (names, ["dog", "cat"]))
        self.assertEqual(GroundingPrompt().prepare(prompt), (names, "dog . cat."))
        self.assertEqual(LocateAnythingPrompt().prepare(prompt), (names, ["dog", "cat"]))
        self.assertEqual(TextPrompt(allow_none=True).prepare(None), ({}, None))
        for hook in (TextPrompt(), GroundingPrompt(), LocateAnythingPrompt()):
            with self.subTest(hook=type(hook).__name__), self.assertRaises(ValueError):
                hook.prepare(None)
            with self.subTest(hook=type(hook).__name__), self.assertRaises(ValueError):
                hook.prepare([])
        with self.assertRaises(ValueError):
            LocateAnythingPrompt().prepare("<box>")

    def test_closed_set_prepare_preserves_sparse_ids_and_fixed_vocabulary(self):
        original = {1: "Person", 7: "Car"}
        hook = ClassPrompt(case_sensitive=False)
        self.assertEqual(hook.prepare("CAR", names=original), ({7: "Car"}, [7]))
        self.assertEqual(hook.prepare(7, names=original), ({7: "Car"}, [7]))
        self.assertEqual(hook.prepare(None, names=original), (original, None))
        self.assertEqual(original, {1: "Person", 7: "Car"})
        with self.assertRaises(ValueError):
            hook.prepare("dog", names=original)

    def test_text_prepare_uses_the_same_normalization_policy_as_call(self):
        for deduplicate in (False, True):
            hook = TextPrompt(deduplicate=deduplicate)
            labels = hook(["Cat", "Cat"])
            self.assertEqual(hook.prepare(["Cat", "Cat"]), (dict(enumerate(labels)), labels))
        defaults = {2: "Car", 7: "Person"}
        self.assertEqual(
            TextPrompt(allow_none=True).prepare(None, names=defaults),
            (defaults, ["Car", "Person"]),
        )

    def test_label_normalization_is_stable_with_spaces_dots_and_uppercase(self):
        prompt = [" CAT . .\t", "cat", "DOG . ", "traffic light . \t"]
        expected = ["cat", "dog", "traffic light"]
        for hook in (ClassPrompt(), TextPrompt(), GroundingPrompt(), LocateAnythingPrompt()):
            with self.subTest(hook=type(hook).__name__):
                normalized = hook.normalize(prompt)
                self.assertEqual(normalized, expected)
                self.assertEqual(hook.normalize(normalized), expected)
        self.assertEqual(
            GroundingPrompt().prepare(prompt),
            ({0: "cat", 1: "dog", 2: "traffic light"}, "cat . dog . traffic light."),
        )
        original = {2: "Car", 5: "traffic light"}
        self.assertEqual(ClassPrompt().prepare(" CAR . ", names=original), ({2: "Car"}, [2]))
        with self.assertRaises(ValueError):
            ClassPrompt(case_sensitive=True).prepare("car", names=original)

    def test_class_prompt(self):
        hook = ClassPrompt(case_sensitive=False)
        names = {0: "Person", 1: "Car"}
        self.assertIsNone(hook(None, names=names))
        self.assertEqual(hook(["person", 1], names=names), [0, 1])
        with self.assertRaises(ValueError):
            hook("unknown", names=names)

    def test_text_and_grounding_and_task_and_visual_and_instruction_prompts(self):
        self.assertEqual(TextPrompt()(["cat", "dog"]), ["cat", "dog"])
        self.assertEqual(GroundingPrompt()(["cat", "dog"]), "cat . dog.")
        self.assertEqual(TaskPrompt()(None), ("<OD>", None))
        self.assertEqual(TaskPrompt()(("<OD>", "cat")), ("<OD>", "cat"))
        img = Image.new("RGB", (50, 50))
        ref_imgs, ref_boxes = BoxReferencePrompt()(
            {"image": img, "boxes": [[1, 2, 10, 20]]}
        )
        self.assertEqual(len(ref_imgs), 1)
        self.assertEqual(ref_boxes, [[[1.0, 2.0, 10.0, 20.0]]])
        with self.assertRaises(ValueError):
            BoxReferencePrompt()({"image": img, "boxes": [[1, 2, 60, 20]]})
        self.assertEqual(InstructionPrompt(default="Find.")(None), "Find.")


class TestKerasImageInputContext(unittest.TestCase):
    def test_engine_context_restores_gradients_and_uses_current_device(self):
        import torch

        model = torch.nn.Linear(2, 2)
        entered = []

        @contextmanager
        def device_scope(device):
            entered.append(device)
            yield

        hook = KerasImageInput()
        for engine in ("torch", "tensorflow", "jax"):
            keras = SimpleNamespace(
                backend=SimpleNamespace(backend=lambda: engine), device=device_scope
            )
            with patch.dict("sys.modules", {"keras": keras}), torch.enable_grad():
                with hook.inference_context(model):
                    self.assertEqual(torch.is_grad_enabled(), engine != "torch")
                self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(entered, ["cpu"])


    def test_tensorflow_context_uses_native_variable_device(self):
        entered = []
        @contextmanager
        def device_scope(device):
            entered.append(device)
            yield
        model = SimpleNamespace(variables=[SimpleNamespace(value=SimpleNamespace(device="/GPU:1"))])
        keras = SimpleNamespace(backend=SimpleNamespace(backend=lambda: "tensorflow"), device=device_scope)
        with patch.dict("sys.modules", {"keras": keras}):
            with KerasImageInput().inference_context(model):
                self.assertEqual(entered, ["/GPU:1"])


class TestNativeImageInputs(unittest.TestCase):
    def test_torchvision_native_conversion_and_mixed_sizes(self):
        import torch
        calls = []
        def processor(image):
            calls.append(image)
            array = np.array(image)
            result = torch.from_numpy(array.transpose(2, 0, 1).copy())
            return result.float()/255 if array.dtype == np.uint8 else result
        model = torch.nn.Linear(1, 1).double()
        images = [Image.new("RGB", (4, 2), "white"), np.full((3, 5, 3), 2.5, np.float32)]
        hook = TorchvisionInput(processor=processor)
        tensors = hook(images, model=model)
        self.assertEqual(len(calls), 2)
        self.assertEqual([tuple(t.shape) for t in tensors], [(3, 2, 4), (3, 3, 5)])
        self.assertEqual(tensors[0].dtype, torch.float64)
        np.testing.assert_allclose(tensors[1].numpy(), 2.5)

    def test_detectron2_original_size_native_augmentation_and_source_copy(self):
        import torch
        original = np.full((4, 6, 3), [1, 2, 3], np.uint8)
        def processor(pixels):
            pixels[0, 0] = 0
            return pixels[:2, :3]
        hook = Detectron2Input(processor=processor)
        record = hook([original], model=torch.nn.Linear(1, 1).double())[0]
        self.assertEqual(tuple(record["image"].shape), (3, 2, 3))
        self.assertEqual((record["height"], record["width"]), (4, 6))
        self.assertEqual(record["image"][:, 1, 1].tolist(), [1, 2, 3])
        np.testing.assert_array_equal(original[0, 0], [1, 2, 3])
        pil_record = hook([Image.new("RGB", (6, 4), (1, 2, 3))], model=torch.nn.Linear(1, 1).double())[0]
        self.assertEqual(pil_record["image"][:, 1, 1].tolist(), [3, 2, 1])
        with self.assertRaises(TypeError):
            Detectron2Input(processor=None)

    def test_mmdet_pipeline_called_once_per_source_and_preserves_samples(self):
        sample = object()
        calls = []
        def pipeline(data):
            calls.append(data)
            return {"inputs": data["img"], "data_samples": sample}
        batch = MMDetectionInput(processor=pipeline)([Image.new("RGB", (2, 3), (1, 2, 3))], text=["cat"], custom_entities=True)
        self.assertEqual(len(calls), 1)
        self.assertIs(batch["data_samples"][0], sample)
        self.assertEqual(calls[0]["img"][0, 0].tolist(), [3, 2, 1])
        self.assertEqual(calls[0]["text"], ["cat"])
        with self.assertRaisesRegex(ValueError, "discarded"):
            MMDetectionInput(processor=lambda data: None)([Image.new("RGB", (2, 3))])

    def test_keras_uint8_transfer_preserves_native_processor_inputs(self):
        import keras
        if keras.backend.backend() != "tensorflow":
            self.skipTest("Requires the TensorFlow backend")
        images = np.arange(2 * 8 * 8 * 3, dtype=np.uint8).reshape(2, 8, 8, 3)
        processor = keras.layers.Resizing(9, 12, data_format="channels_last")
        reference = KerasImageInput(processor=processor)
        hook = KerasImageInput(processor=processor, transfer_uint8=True)
        for batch in (images, images[:1], images.astype(np.float32) / 255,
                      [images[0], images[1, :5]]):
            expected, actual = reference(batch), hook(batch)
            self.assertEqual(actual.dtype, expected.dtype)
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())

    def test_keras_mixed_size_resize_and_native_unpack(self):
        import keras
        processor = keras.layers.Resizing(8, 12, data_format="channels_last")
        images = [Image.new("RGB", (13, 17), "white"), Image.new("RGB", (9, 5), "white")]
        hook = KerasImageInput(processor=processor)
        batch = hook(images)
        self.assertEqual(tuple(batch.shape), (2, 8, 12, 3))
        np.testing.assert_allclose(keras.ops.convert_to_numpy(batch), 255, atol=1e-4)
        calls = []
        def native(image):
            calls.append(image)
            return processor(image), None, None
        unpacked = KerasImageInput(processor=native, unpack=True)(images)
        np.testing.assert_allclose(keras.ops.convert_to_numpy(unpacked), 255, atol=1e-4)
        self.assertEqual(len(calls), 2)
        with self.assertRaisesRegex(ValueError, "Mixed-size"):
            KerasImageInput()(images)

    def test_tensorflow_signature_accepts_torch_processor_output(self):
        import tensorflow as tf
        import torch

        def process(batch):
            device = "cuda" if torch.cuda.is_available() else "cpu"
            return torch.ones(tuple(batch.shape), device=device, requires_grad=True)

        hook = TFDetectionInput(
            spec=tf.TensorSpec((None, 2, 3, 3), tf.float32), processor=process
        )
        pixels = np.zeros((2, 3, 3), dtype=np.uint8)
        np.testing.assert_array_equal(hook([pixels]).numpy(), np.ones((1, 2, 3, 3)))

    def test_tensorflow_native_resize_and_signature_packing(self):
        import tensorflow as tf
        processor = tf.keras.Sequential([tf.keras.layers.Resizing(2, 3), tf.keras.layers.Rescaling(1/255)])
        hook = TFDetectionInput(spec=tf.TensorSpec((None, 2, 3, 3), tf.float32), input_name="images", processor=processor)
        output = hook([Image.new("RGB", (9, 5), "white"), Image.new("L", (3, 7), 255)])
        np.testing.assert_allclose(output["images"].numpy(), np.ones((2, 2, 3, 3)))
        with self.assertRaisesRegex(NotImplementedError, "Mixed-size"):
            TFDetectionInput(spec=tf.TensorSpec((None, None, None, 3), tf.uint8))([Image.new("RGB", (3, 2)), Image.new("RGB", (2, 3))])
        with self.assertRaisesRegex(NotImplementedError, "batch of 1"):
            TFDetectionInput(spec=tf.TensorSpec((1, None, None, 3), tf.uint8))(
                [Image.new("RGB", (3, 2))] * 2
            )

    def test_paddle_native_batch_policy_and_model_place(self):
        calls = []
        def sample(record):
            record["image"][0, 0] = 0
            record["image"] = record["image"].transpose(2, 0, 1)
            return record
        def batch(records):
            calls.append(records)
            return {"image": np.zeros((len(records), 3, 16, 16), np.float32), "im_shape": np.stack([r["im_shape"] for r in records]), "scale_factor": np.stack([r["scale_factor"] for r in records])}
        places = []
        paddle = SimpleNamespace(to_tensor=lambda value, place: places.append(place) or value)
        parameter = SimpleNamespace(place="gpu:1")
        model = SimpleNamespace(parameters=lambda: [parameter])
        source = np.full((2, 4, 3), 255, np.uint8)
        with patch.dict("sys.modules", {"paddle": paddle}):
            hook = PaddleDetectionInput(sample_pipeline=sample, batch_pipeline=batch)
            feeds = hook([source, np.full((4, 2, 3), 255, np.uint8)], model=model)
            self.assertEqual(feeds["image"].shape, (2, 3, 16, 16))
            np.testing.assert_array_equal(feeds["im_shape"], [[2, 4], [4, 2]])
        self.assertEqual(len(calls), 1)
        self.assertEqual(places, ["gpu:1"]*3)
        np.testing.assert_array_equal(source, 255)

    def test_hooks_reject_unmaterialized_images(self):
        from klygo import media
        hook = KerasImageInput()
        with self.assertRaisesRegex(TypeError, "materialized"):
            hook([media.load(np.zeros((2, 3, 3), np.uint8))[0]])


class TestOutputHooksAndScoreless(unittest.TestCase):
    def test_retinanet_native_heads_split_by_image(self):
        hook = KerasDetectionOutput()
        outputs = {"bbox_regression": np.zeros((2, 7, 4)), "cls_logits": np.ones((2, 7, 80))}
        outputs["cls_logits"][1] *= 3
        a, b = hook.split_native(outputs, 2)
        self.assertEqual(a["bbox_regression"].shape, (7, 4))
        np.testing.assert_array_equal(b["cls_logits"], outputs["cls_logits"][1])
        from klygo.models.detection._inference import UnsupportedInference
        with self.assertRaisesRegex(UnsupportedInference, "batch dimension"):
            hook.split_native(outputs, 3)

    def test_output_conversion_does_not_apply_filter_controls(self):
        images = [Image.new("RGB", (32, 32))]
        predictions = [
            {
                "boxes": [[-5, -5, 20, 20], [-5, -5, 20, 20]],
                "scores": [0.01, 0.9],
                "labels": [0, 1],
            }
        ]
        hook = DetectionOutput()
        result = hook(
            images,
            predictions,
            names={0: "cat", 1: "dog"},
            threshold=1,
            classes=[],
            iou=0,
            max_detections=0,
        )
        self.assertEqual(result[0].labels, ["cat", "dog"])
        np.testing.assert_allclose(result[0].scores, [0.01, 0.9])
        np.testing.assert_allclose(result[0].xyxy, predictions[0]["boxes"])
        self.assertIs(hook(images, predictions, native=True), predictions)
        filtered = result[0].transform(post.threshold(0.5)).keep(["dog"])
        self.assertEqual(filtered.labels, ["dog"])

    def test_yolo_batch_owns_arrays_and_keeps_empty_frames(self):
        import torch
        from klygo.models.detection.results import build_detections

        hook = UltralyticsDetectionOutput()
        names = {2: "cat", 7: "dog"}
        images = [np.zeros((9, 12, 3), np.uint8) for _ in range(3)]
        class Boxes:
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

        for convert in (np.asarray, torch.as_tensor):
            arrays = [convert(np.array(rows, dtype=np.float32).reshape(-1, 6)) for rows in (
                [[0, 1, 3, 5, .7, 7], [2, 3, 7, 8, .8, 2]], [], [[1, 2, 4, 6, .6, 2]]
            )]
            results = [SimpleNamespace(boxes=Boxes(x), names=names) for x in arrays]
            expected = build_detections(images, hook.format(results), names=names)
            with patch("klygo.models.detection._hooks_outputs.build_detections",
                       side_effect=AssertionError("unexpected fallback")):
                actual = hook(images, results, names=names, metadata={"x": []})
            self.assertIs(hook(images, results, native=True), results)
            arrays[0][0, 0] = 99
            actual[0].metadata["x"].append(1)
            self.assertEqual(actual[1].metadata["x"], [])
            self.assertEqual([len(f) for f in actual], [2, 0, 1])
            for a, b in zip(actual, expected):
                for key in ("boxes", "scores", "labels", "class_ids", "uids", "frame_index", "image_size"):
                    np.testing.assert_array_equal(getattr(a, key), getattr(b, key))

    def test_yolo_batch_preserves_validation_and_custom_formats(self):
        import torch

        hook = UltralyticsDetectionOutput()
        names = {0: "cat"}
        image = np.zeros((8, 8, 3), np.uint8)
        rows = torch.tensor([[1., 2., 4., 6., .8, 0.], [1., 1., 1., 1., .5, 0.]])
        results = [SimpleNamespace(boxes=rows, names=names)]
        self.assertEqual(len(hook(image, results, names=names)[0]), 1)
        rows[1, 2:4] = 4
        for score in (1.1, float("nan"), -0.5):
            rows[1, 4] = score
            with self.assertRaisesRegex(ValueError, "score"):
                hook(image, results, names=names)
        rows[1, 4] = .7
        with self.assertRaisesRegex(ValueError, "same length"):
            hook([image, image], results, names=names)
        with patch.object(hook, "format", return_value=[{}]) as custom:
            self.assertEqual(len(hook(image, results, names=names)[0]), 0)
            custom.assert_called_once()

    def test_detection_and_grounded_and_scoreless_outputs(self):
        det_out = DetectionOutput().format(
            [{"boxes": [[1, 2, 10, 20]], "scores": [0.9], "labels": [0]}],
            names={0: "cat"},
        )
        self.assertEqual(det_out[0]["labels"], ["cat"])

        grd_out = GroundedDetectionOutput().format(
            [
                {
                    "boxes": [[1, 2, 10, 20], [2, 3, 8, 9]],
                    "scores": [0.8, 0.5],
                    "text_labels": ["cat", " "],
                }
            ],
        )
        self.assertEqual(grd_out[0]["labels"], ["cat"])

        sc_out = ScorelessDetectionOutput().format(
            {"<OD>": {"bboxes": [[1, 2, 10, 20]], "labels": ["cat"]}},
            task="<OD>",
        )
        self.assertIsNone(sc_out[0]["scores"])
        frames = build_detections([Image.new("RGB", (32, 32))], sc_out)
        self.assertFalse(frames[0].metadata["confidence_available"])
        # Thresholding scoreless detections must be a no-op
        filtered = frames[0].transform(post.threshold(0.95))
        self.assertEqual(len(filtered), 1)

    def test_ultralytics_tf_keras_d2_mmdet_paddle_outputs(self):
        # Ultralytics
        fake_boxes = SimpleNamespace(
            data=np.array([[1, 2, 10, 20, 0.9, 0]], dtype=np.float32)
        )

        # mimic len(boxes) == 1
        class BoxesObj:
            data = np.array([[1, 2, 10, 20, 0.9, 0]], dtype=np.float32)

            def __len__(self):
                return 1

        ultra = UltralyticsDetectionOutput().format(
            [SimpleNamespace(boxes=BoxesObj(), names={0: "person"})]
        )
        self.assertEqual(ultra[0]["labels"], ["person"])
        with self.assertRaises(ValueError):
            UltralyticsDetectionOutput().format(
                [SimpleNamespace(boxes=None, obb=object())]
            )

        # TFOD
        tf_out = TFDetectionOutput().format(
            {
                "detection_boxes": np.array([[[0.1, 0.2, 0.5, 0.8]]]),
                "detection_scores": np.array([[0.95]]),
                "detection_classes": np.array([[1]]),
                "num_detections": np.array([1]),
            },
            image_sizes=[(100, 200)],
            names={0: "person"},
        )
        np.testing.assert_allclose(tf_out[0]["boxes"], [[20.0, 20.0, 80.0, 100.0]])
        self.assertEqual(tf_out[0]["labels"], ["person"])

        # Keras
        keras_out = KerasDetectionOutput(box_format="yxyx").format(
            {
                "boxes": np.array([[[10, 20, 50, 80], [0, 0, 0, 0]]]),
                "confidence": np.array([[0.9, -1.0]]),
                "classes": np.array([[0, -1]]),
                "num_detections": np.array([2]),
            },
            names={0: "dog"},
        )
        np.testing.assert_allclose(keras_out[0]["boxes"], [[20.0, 10.0, 80.0, 50.0]])
        self.assertEqual(keras_out[0]["labels"], ["dog"])

        # Detectron2
        d2_out = Detectron2Output().format(
            [
                SimpleNamespace(
                    pred_boxes=SimpleNamespace(tensor=np.array([[1, 2, 10, 20]])),
                    scores=np.array([0.7]),
                    pred_classes=np.array([0]),
                )
            ],
            names={0: "cat"},
        )
        self.assertEqual(d2_out[0]["labels"], ["cat"])

        # MMDetection 3.x
        mm_out = MMDetectionOutput().format(
            [
                SimpleNamespace(
                    pred_instances=SimpleNamespace(
                        bboxes=SimpleNamespace(tensor=np.array([[1, 2, 10, 20]])),
                        scores=np.array([0.8]),
                        labels=np.array([0]),
                    )
                )
            ],
            names={0: "car"},
        )
        self.assertEqual(mm_out[0]["labels"], ["car"])

        # PaddleDetection
        pad_out = ConcatenatedDetectionOutput().format(
            (np.array([[0, 0.9, 1, 2, 10, 20]]), np.array([1, 0])),
            names={0: "bus"},
        )
        self.assertEqual(len(pad_out), 2)
        self.assertEqual(pad_out[0]["labels"], ["bus"])
        self.assertEqual(len(pad_out[1]["boxes"]), 0)


class TestNativeFailFast(unittest.TestCase):
    def test_native_and_packed_fails_before_source_io(self):
        class SpyDetector(Detector):
            called = False

            def forward(self, images, prompt=None, **kwargs):
                self.called = True
                return []

        det = SpyDetector()
        with self.assertRaisesRegex(
            NotImplementedError, "packed=True requires materialized"
        ):
            det.predict("nonexistent_video.mp4", native=True, packed=True)
        self.assertFalse(det.called)


if __name__ == "__main__":
    unittest.main()

"""Fair single-image Origin runners, device barriers, and bidirectional hook profiling."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
from PIL import Image


ALL_13_MODELS: List[str] = [
    "ultralytics/yolov8n",
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
    "huggingface/detr-resnet-50",
    "torch/tiny-yolov2-voc",
    "keras/tiny-yolov2-voc",
    "keras-hub/dfine-nano-coco",
    "keras-cv/yolo-v8-m-pascalvoc",
    "tensorflow/ssd-mobilenet-v2-320-coco",
    "rfdetr/nano",
    "detectron2/faster-rcnn-r50-fpn",
    "mmdet/rtmdet-tiny",
    "paddledetection/ppyoloe-plus-s-coco",
    "super-gradients/yolo-nas-s",
]

MODEL_PROFILE_MAP: Dict[str, str] = {
    "ultralytics/yolov8n": "ultralytics",
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn": "torchvision",
    "huggingface/detr-resnet-50": "transformers",
    "torch/tiny-yolov2-voc": "torch",
    "keras/tiny-yolov2-voc": "keras",
    "keras-hub/dfine-nano-coco": "keras-hub",
    "keras-cv/yolo-v8-m-pascalvoc": "keras-cv",
    "tensorflow/ssd-mobilenet-v2-320-coco": "tensorflow",
    "rfdetr/nano": "rfdetr",
    "detectron2/faster-rcnn-r50-fpn": "detectron2",
    "mmdet/rtmdet-tiny": "mmdet",
    "paddledetection/ppyoloe-plus-s-coco": "paddle",
    "super-gradients/yolo-nas-s": "super-gradients",
}

WAVES: Dict[int, List[str]] = {
    1: [
        "ultralytics/yolov8n",
        "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
        "huggingface/detr-resnet-50",
    ],
    2: [
        "torch/tiny-yolov2-voc",
        "keras/tiny-yolov2-voc",
        "keras-hub/dfine-nano-coco",
        "keras-cv/yolo-v8-m-pascalvoc",
    ],
    3: [
        "tensorflow/ssd-mobilenet-v2-320-coco",
        "rfdetr/nano",
        "detectron2/faster-rcnn-r50-fpn",
    ],
    4: [
        "mmdet/rtmdet-tiny",
        "paddledetection/ppyoloe-plus-s-coco",
        "super-gradients/yolo-nas-s",
    ],
}


def sync_device(device: str) -> None:
    """Explicitly synchronize active accelerator device before/after timing."""
    if not (device.startswith("cuda") or device.startswith("gpu")):
        return
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass
    try:
        import paddle

        if paddle.device.is_compiled_with_cuda():
            paddle.device.synchronize()
    except ImportError:
        pass
    try:
        import tensorflow as tf

        if tf.config.list_physical_devices("GPU"):
            tf.config.experimental.get_memory_info("GPU:0")
    except Exception:
        pass


def _resolve_torch_dtype(dtype: str):
    import torch

    clean = dtype.lower().replace("torch.", "")
    if clean == "float16":
        return torch.float16
    if clean == "bfloat16":
        return torch.bfloat16
    return torch.float32


def make_original_runner(
    model_id: str,
    device: str,
    dtype: str,
    detector: Any,
) -> Callable[[Image.Image], Any]:
    """Build a single-image native Origin runner sharing ``detector.model`` (no Klygo hooks)."""
    post_cfg = dict(getattr(detector, "metadata", {}).get("post", {}))
    threshold = float(post_cfg.get("threshold", 0.25))

    if model_id == "ultralytics/yolov8n":
        native_model = detector.model
        iou = float(post_cfg.get("iou", 0.7))
        half = dtype.lower() == "float16"

        def run_orig(img: Image.Image):
            return native_model.predict(
                source=[img], conf=threshold, iou=iou, half=half, verbose=False, device=device
            )

        return run_orig

    if model_id == "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn":
        import torch
        from torchvision.transforms import functional as F

        native_model = detector.model
        t_dtype = _resolve_torch_dtype(dtype)

        def run_orig(img: Image.Image):
            tensor = F.to_tensor(img).to(device=device, dtype=t_dtype)
            with torch.inference_mode():
                return native_model([tensor])

        return run_orig

    if model_id == "huggingface/detr-resnet-50":
        import torch

        proc = detector.processor
        native_model = detector.model
        t_dtype = _resolve_torch_dtype(dtype)

        def run_orig(img: Image.Image):
            inputs = proc(images=[img], return_tensors="pt")
            casted = {
                k: v.to(device=device, dtype=t_dtype) if torch.is_floating_point(v) else v.to(device=device)
                for k, v in inputs.items()
            }
            autocast_ctx = (
                torch.amp.autocast("cuda", dtype=t_dtype)
                if device.startswith("cuda") and t_dtype in (torch.float16, torch.bfloat16)
                else torch.no_grad()
            )
            with torch.inference_mode(), autocast_ctx:
                raw = native_model(**casted)
            return proc.post_process_object_detection(
                raw, target_sizes=[(img.height, img.width)], threshold=threshold
            )

        return run_orig

    if model_id == "torch/tiny-yolov2-voc":
        import torch
        from torchvision.transforms import v2

        native_model = detector.model
        size = int(getattr(detector, "image_size", (416, 416))[0])
        t_dtype = _resolve_torch_dtype(dtype)
        proc = v2.Compose([
            v2.ToImage(),
            v2.Resize((size, size), antialias=False),
            v2.ToDtype(torch.float32, scale=True),
        ])

        def run_orig(img: Image.Image):
            batch = torch.stack([proc(img)]).to(device=device, dtype=t_dtype)
            with torch.inference_mode():
                return native_model(batch)

        return run_orig

    if model_id == "keras/tiny-yolov2-voc":
        import keras
        import torch

        native_model = detector.model
        size = int(getattr(detector, "image_size", (416, 416))[0])
        resizer = keras.layers.Resizing(size, size, data_format="channels_last")
        rescaler = keras.layers.Rescaling(1.0 / 255)

        def run_orig(img: Image.Image):
            with keras.device(device), torch.no_grad():
                t = keras.ops.convert_to_tensor(np.asarray(img), dtype=dtype)
                x = keras.ops.stack([rescaler(resizer(t))])
                return native_model(x, training=False)

        return run_orig

    if model_id == "keras-hub/dfine-nano-coco":
        import keras
        import torch

        native_model = detector.model

        def run_orig(img: Image.Image):
            with keras.device(device), torch.no_grad():
                t = keras.ops.convert_to_tensor(np.asarray(img), dtype=dtype)
                out = native_model.preprocessor(keras.ops.expand_dims(t, 0))
                if isinstance(out, tuple):
                    out = out[0]
                return native_model(out, training=False)

        return run_orig

    if model_id == "keras-cv/yolo-v8-m-pascalvoc":
        import keras
        import torch

        native_model = detector.model
        h, w = getattr(detector, "image_size", (640, 640))
        resizer = keras.layers.Resizing(h, w, data_format="channels_last")

        def run_orig(img: Image.Image):
            with keras.device(device), torch.no_grad():
                t = keras.ops.convert_to_tensor(np.asarray(img), dtype=dtype)
                x = keras.ops.stack([resizer(t)])
                return native_model(x, training=False)

        return run_orig

    if model_id == "tensorflow/ssd-mobilenet-v2-320-coco":
        import tensorflow as tf

        native_fn = detector.model.signatures["serving_default"]
        tf_dev = "/GPU:0" if (device.startswith("cuda") and tf.config.list_physical_devices("GPU")) else "/CPU:0"

        def run_orig(img: Image.Image):
            with tf.device(tf_dev):
                t = tf.convert_to_tensor(np.asarray(img)[None, ...], dtype=tf.uint8)
                return native_fn(t)

        return run_orig

    if model_id == "rfdetr/nano":
        native_model = detector.model

        def run_orig(img: Image.Image):
            return native_model.predict([img], threshold=threshold)

        return run_orig

    if model_id == "detectron2/faster-rcnn-r50-fpn":
        import torch
        from detectron2.data import transforms as T

        native_model = detector.model
        aug = T.ResizeShortestEdge([800, 800], 1333)
        t_dtype = _resolve_torch_dtype(dtype)

        def run_orig(img: Image.Image):
            bgr = np.asarray(img)[:, :, ::-1].copy()
            h, w = bgr.shape[:2]
            transformed = aug.get_transform(bgr).apply_image(bgr)
            tensor = torch.as_tensor(transformed.astype("float32").transpose(2, 0, 1)).to(dtype=t_dtype)
            with torch.inference_mode():
                return native_model([{"image": tensor, "height": h, "width": w}])

        return run_orig

    if model_id == "mmdet/rtmdet-tiny":
        import torch
        from mmcv.transforms import Compose
        from mmengine.dataset import pseudo_collate
        from mmdet.utils import get_test_pipeline_cfg

        native_model = detector.model
        pipeline_cfg = [
            dict(step)
            for step in get_test_pipeline_cfg(native_model.cfg)
            if isinstance(step, dict) and step.get("type") not in {"LoadImageFromFile", "LoadAnnotations"}
        ]
        pipeline = Compose(pipeline_cfg)

        t_dtype = _resolve_torch_dtype(dtype)
        autocast_ctx = (
            torch.amp.autocast("cuda", dtype=t_dtype)
            if device.startswith("cuda") and t_dtype in (torch.float16, torch.bfloat16)
            else torch.no_grad()
        )

        def run_orig(img: Image.Image):
            bgr = np.asarray(img)[:, :, ::-1].copy()
            h, w = bgr.shape[:2]
            sample = pipeline({"img": bgr, "img_shape": (h, w), "ori_shape": (h, w), "img_id": 0})
            batch = pseudo_collate([sample])
            with torch.inference_mode(), autocast_ctx:
                return native_model.test_step(batch)

        return run_orig

    if model_id == "paddledetection/ppyoloe-plus-s-coco":
        import paddle
        from ppdet import model_zoo
        from ppdet.core.workspace import load_config
        from ppdet.data.reader import BatchCompose, Compose

        native_model = detector.model
        paddle.set_device("gpu:0" if device.startswith("cuda") else "cpu")

        cfg = load_config(model_zoo.get_config_file(detector.model_id))
        reader = cfg["TestReader"]
        sample_transforms = [
            {name: params or {} for name, params in step.items() if name != "Decode"}
            for step in reader["sample_transforms"]
        ]
        sample_pipeline = Compose(
            [step for step in sample_transforms if step], num_classes=len(detector.names)
        )
        batch_pipeline = BatchCompose(
            reader.get("batch_transforms", []),
            num_classes=len(detector.names),
            collate_batch=reader.get("collate_batch", True),
        )
        param = next(iter(native_model.parameters()), None)
        place = param.place if param is not None else None
        param_dtype = getattr(param, "dtype", None)

        def run_orig(img: Image.Image):
            from contextlib import nullcontext

            rgb = np.asarray(img)
            rec = sample_pipeline({
                "image": rgb.copy(),
                "h": rgb.shape[0],
                "w": rgb.shape[1],
                "im_shape": np.asarray(rgb.shape[:2], np.float32),
                "scale_factor": np.ones(2, np.float32),
            })
            batch = batch_pipeline([rec])
            tensors = {key: paddle.to_tensor(value, place=place) for key, value in batch.items()}
            use_amp = dtype.lower() == "float16"
            if param_dtype is not None and not use_amp:
                tensors["image"] = tensors["image"].astype(param_dtype)
            amp_ctx = (
                paddle.amp.auto_cast(enable=True, dtype="float16", level="O1")
                if use_amp
                else nullcontext()
            )
            with paddle.no_grad(), amp_ctx:
                return native_model(tensors)

        return run_orig

    if model_id == "super-gradients/yolo-nas-s":
        native_model = detector.model
        sg_iou = float(post_cfg.get("iou", 0.7))
        sg_fp16 = bool(post_cfg.get("fp16", dtype.lower() == "float16"))

        def run_orig(img: Image.Image):
            return native_model.predict([img], conf=threshold, iou=sg_iou, fp16=sg_fp16)

        return run_orig

    raise ValueError(f"Unsupported model_id: {model_id!r}")


def profile_bidirectional(
    detector: Any,
    orig_fn: Callable[[Image.Image], Any],
    sample_image: Image.Image,
    device: str,
    *,
    iters: int = 10,
) -> Dict[str, Any]:
    """Profile both Origin and Raw outside timing when |overhead| > 10%."""
    orig_ms: List[float] = []
    raw_ms: List[float] = []
    hook_ms: List[float] = []
    input_hook = getattr(detector, "input_hook", None)

    for _ in range(iters):
        sync_device(device)
        t0 = time.perf_counter_ns()
        orig_fn(sample_image)
        sync_device(device)
        orig_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        sync_device(device)
        t0 = time.perf_counter_ns()
        detector.predict([sample_image], mode="raw", verbose=False)
        sync_device(device)
        raw_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

        if input_hook is not None and callable(input_hook):
            try:
                sync_device(device)
                t0 = time.perf_counter_ns()
                input_hook([sample_image])
                sync_device(device)
                hook_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
            except Exception:
                pass

    return {
        "origin_mean_ms": round(float(np.mean(orig_ms)), 4),
        "raw_mean_ms": round(float(np.mean(raw_ms)), 4),
        "input_hook_mean_ms": round(float(np.mean(hook_ms)), 4) if hook_ms else None,
        "iters": iters,
    }

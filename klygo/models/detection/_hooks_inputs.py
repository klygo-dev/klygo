"""Input, prompt, and output hooks for object detection models."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np


def _torch_model_device_dtype(model: Any) -> tuple[Any, Any]:
    import torch

    if model is not None:
        hf_map = getattr(model, "hf_device_map", None)
        if isinstance(hf_map, Mapping) and hf_map:
            first_dev = next(
                (v for v in hf_map.values() if str(v) not in ("disk", "meta")),
                None,
            )
            if first_dev is not None:
                dev_obj = torch.device(
                    f"cuda:{first_dev}" if isinstance(first_dev, int) else first_dev
                )
                dtype = getattr(model, "dtype", None)
                if dtype is None and hasattr(model, "parameters"):
                    for param in model.parameters():
                        if param.device.type != "meta":
                            dtype = param.dtype
                            break
                return dev_obj, (dtype or torch.float32)

    if model is not None and hasattr(model, "parameters"):
        for param in model.parameters():
            if param.device.type != "meta":
                return param.device, param.dtype
    dev = getattr(model, "device", "cpu") if model is not None else "cpu"
    dtype = getattr(model, "dtype", torch.float32) if model is not None else torch.float32
    return torch.device(dev), dtype


def _images(images, *, target_color: str = "RGB"):
    """Validate materialized native inputs and convert to ``target_color`` ('RGB' or 'BGR')."""
    from PIL import Image

    import cv2

    target = target_color.upper()
    if target not in ("RGB", "BGR"):
        raise ValueError("target_color must be 'RGB' or 'BGR'")

    if isinstance(images, np.ndarray) and images.ndim == 4:
        images = list(images)
    elif isinstance(images, (Image.Image, np.ndarray)):
        images = [images]

    if not isinstance(images, (list, tuple)) or not len(images):
        raise TypeError("Input hooks require a nonempty image or list of images")

    result = []
    for image in images:
        if type(image).__name__ == "LazyImage" or not isinstance(image, (Image.Image, np.ndarray)):
            raise TypeError("Input hooks accept materialized PIL images or NumPy arrays only")

        if isinstance(image, Image.Image):
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            if target == "BGR":
                image = np.ascontiguousarray(np.asarray(rgb)[..., ::-1])
            else:
                image = rgb
        else:
            if image.dtype not in (np.uint8, np.float32):
                raise TypeError("Image input arrays must be uint8 or float32")
            if not image.size:
                raise ValueError("Image inputs must be nonempty")
            if image.ndim == 2 or (image.ndim == 3 and image.shape[-1] == 1):
                gray = image if image.ndim == 2 else image[..., 0]
                image = np.repeat(gray[..., None], 3, axis=-1)
                result.append(np.ascontiguousarray(image))
                continue
            if image.ndim != 3 or image.shape[-1] not in (3, 4) or min(image.shape) <= 0:
                raise ValueError("Image inputs must be nonempty HWC arrays with 1, 3, or 4 channels")

            source_color = getattr(image, "_color_space", None) or (
                "BGRA" if image.shape[-1] == 4 else "BGR"
            )
            if source_color in ("BGR", "BGRA"):
                if target == "RGB":
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                else:
                    if image.shape[-1] != 3 or not image.flags.c_contiguous:
                        image = np.ascontiguousarray(image[..., :3])
            elif source_color in ("RGB", "RGBA"):
                if target == "BGR":
                    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                else:
                    image = np.ascontiguousarray(image[..., :3])
            else:
                raise ValueError(
                    "Native image inputs must use BGR/BGRA, RGB/RGBA, or GRAY"
                )

        result.append(image)

    return result


class ImageBatchInput:
    """Validate and normalize materialized image batches."""

    def __call__(self, images):
        return _images(images)


class TorchvisionInput:
    """Apply the native image processor, retaining a list of CHW tensors."""

    def __init__(self, *, processor):
        if not callable(processor):
            raise TypeError("processor must be callable")
        self.processor = processor

    @contextmanager
    def inference_context(self):
        import torch

        with torch.inference_mode():
            yield

    def __call__(self, images, *, model=None, device=None, dtype=None):
        import torch

        m_device, m_dtype = _torch_model_device_dtype(model)
        target_dev = torch.device(device or m_device)
        target_dtype = dtype or m_dtype
        is_cuda = target_dev.type == "cuda"
        tensors = []
        for image in _images(images):
            tensor = self.processor(image)
            if is_cuda and tensor.device.type == "cpu":
                tensor = tensor.pin_memory()
            tensors.append(tensor.to(device=target_dev, dtype=target_dtype, non_blocking=is_cuda))
        return tensors


class TorchImageInput:
    """Apply the native processor and stack NCHW directly, with no NHWC detour."""

    def __init__(self, *, processor):
        if not callable(processor):
            raise TypeError("processor must be callable")
        self.processor = processor

    @contextmanager
    def inference_context(self):
        import torch

        with torch.inference_mode():
            yield

    def _stack(self, images, device):
        import torch

        tensors = [self.processor(image) for image in images]
        first = tensors[0]
        # Stack directly into the transfer buffer, avoiding a second CPU batch copy.
        if device.type == "cuda" and all(
            t.device.type == "cpu" and t.dtype == first.dtype and t.shape == first.shape
            and t.layout == torch.strided and not t.requires_grad for t in tensors
        ):
            out = torch.empty((len(tensors), *first.shape), dtype=first.dtype,
                              device="cpu", pin_memory=True)
            return torch.stack(tensors, out=out)
        return torch.stack(tensors)

    def __call__(self, images, *, model):
        import torch

        device, dtype = _torch_model_device_dtype(model)
        batch = self._stack(_images(images), device)
        if batch.ndim != 4 or batch.shape[1] != 3 or min(batch.shape) <= 0:
            raise ValueError("TorchImageInput processor must return three-channel CHW tensors")
        is_cuda = device.type == "cuda"
        if is_cuda and batch.device.type == "cpu" and not batch.is_pinned():
            batch = batch.pin_memory()
        batch = batch.to(device=device, dtype=dtype, non_blocking=is_cuda)
        min_val, max_val = torch.aminmax(batch)
        if not (min_val >= 0 and max_val <= 1):
            raise ValueError("TorchImageInput processor must return finite pixels in [0, 1]")
        return batch


class KerasImageInput:
    """Apply a native processor to one image batch without inference grouping."""

    def __init__(self, *, processor=None, unpack=False, dtype="float32", transfer_uint8=False):
        if processor is not None and not callable(processor):
            raise TypeError("processor must be callable")
        self.processor, self.unpack, self.dtype = processor, unpack, dtype
        self.transfer_uint8 = transfer_uint8

    @staticmethod
    @contextmanager
    def dtype_policy(keras_mod: Any, dtype: Any):
        """Temporarily apply a Keras global dtype policy while building or loading a model."""
        if not dtype:
            yield
            return
        policy_mod = getattr(keras_mod, "mixed_precision", None)
        if policy_mod is None or not hasattr(policy_mod, "global_policy"):
            yield
            return
        previous = policy_mod.global_policy()
        policy_mod.set_global_policy(str(dtype))
        try:
            yield
        finally:
            policy_mod.set_global_policy(previous)

    @contextmanager
    def inference_context(self, model):
        """Place inputs with native variables and disable Torch gradients."""
        import keras

        scope, inference = nullcontext(), nullcontext()
        if keras.backend.backend() == "torch":
            import torch

            inference = torch.no_grad()
            param = next(model.parameters(), None) if hasattr(model, "parameters") else None
            if param is not None:
                scope = keras.device(str(param.device))
        elif keras.backend.backend() == "tensorflow":
            variable = next(iter(getattr(model, "variables", ())), None)
            if variable is not None:
                scope = keras.device(variable.value.device)
        with scope, inference:
            yield

    def __call__(self, images, *, dtype=None):
        import keras

        images = _images(images)
        # Transfer one byte per channel and cast on the model device. uint8
        # values are exactly representable in the processor's float32 input.
        if (self.transfer_uint8 and self.processor is not None
                and (dtype or self.dtype) == "float32" and keras.backend.backend() == "tensorflow"
                and all(isinstance(x, np.ndarray) and x.dtype == np.uint8
                        and x.shape == images[0].shape for x in images)):
            import tensorflow as tf

            batch = tf.cast(tf.convert_to_tensor(np.stack(images)), tf.float32)
            output = self.processor(batch)
            return keras.utils.unpack_x_y_sample_weight(output)[0] if self.unpack else output
        tensors = [
            keras.ops.convert_to_tensor(np.asarray(image), dtype=dtype or self.dtype)
            for image in images
        ]

        if self.processor is None:
            if len({tuple(t.shape) for t in tensors}) != 1:
                raise ValueError("Mixed-size inputs require a native resizing processor")
            return keras.ops.stack(tensors)

        if len({tuple(t.shape) for t in tensors}) == 1:
            output = self.processor(keras.ops.stack(tensors))
            return keras.utils.unpack_x_y_sample_weight(output)[0] if self.unpack else output
        # Native preprocessing may resize each source, then pack one inference batch.
        outputs = [self.processor(keras.ops.expand_dims(t, 0)) for t in tensors]
        if self.unpack:
            outputs = [keras.utils.unpack_x_y_sample_weight(t)[0] for t in outputs]
        outputs = [t[0] for t in outputs]
        if len({tuple(t.shape) for t in outputs}) != 1:
            raise ValueError("Native processor did not produce stackable image shapes")
        return keras.ops.stack(outputs)


class Detectron2Input:
    """Apply native augmentation and create original-size Detectron2 records."""

    def __init__(self, *, processor, input_format="BGR"):
        if input_format not in ("RGB", "BGR"):
            raise ValueError("input_format must be RGB or BGR")
        if not callable(processor) and not callable(getattr(processor, "get_transform", None)):
            raise TypeError("processor must be callable or expose get_transform")
        self.processor, self.input_format = processor, input_format

    @contextmanager
    def inference_context(self):
        import torch

        with torch.inference_mode():
            yield

    def __call__(self, images, *, model):
        import torch

        device, dtype = _torch_model_device_dtype(model)
        records = []
        for image in _images(images, target_color=self.input_format):
            pixels = np.array(np.asarray(image), copy=True, order="C")
            height, width = pixels.shape[:2]
            if hasattr(self.processor, "get_transform"):
                pixels = self.processor.get_transform(pixels).apply_image(pixels)
            else:
                pixels = self.processor(pixels)
            records.append(
                {
                    "image": torch.as_tensor(np.ascontiguousarray(pixels.transpose(2, 0, 1))).to(
                        device=device, dtype=dtype
                    ),
                    "height": height,
                    "width": width,
                }
            )
        return records


class MMDetectionInput:
    """Run the native ndarray pipeline, then collate one test_step input."""

    def __init__(self, *, processor):
        if not callable(processor):
            raise TypeError("processor must be callable")
        self.processor = processor

    @contextmanager
    def inference_context(self, model: Any = None, *, dtype: Any = None, device: Any = None):
        import torch

        param = (
            next(iter(model.parameters()), None)
            if model is not None and hasattr(model, "parameters")
            else None
        )
        dev_type = param.device.type if param is not None else str(device or "")
        t_dtype = dtype or getattr(param, "dtype", None)
        if str(dev_type).startswith("cuda") and t_dtype in (torch.float16, torch.bfloat16):
            autocast = torch.amp.autocast("cuda", dtype=t_dtype)
        elif str(dev_type) == "cpu" and t_dtype == torch.bfloat16:
            autocast = torch.amp.autocast("cpu", dtype=torch.bfloat16)
        else:
            autocast = nullcontext()
        with torch.inference_mode(), autocast:
            yield

    def __call__(self, images, *, text=None, custom_entities=False):
        records = []
        for index, image in enumerate(_images(images, target_color="BGR")):
            data = {"img": np.ascontiguousarray(np.asarray(image)), "img_id": index}
            if text is not None:
                data.update(text=text, custom_entities=custom_entities)
            record = self.processor(data)
            if record is None:
                raise ValueError("MMDetection pipeline discarded an inference image")
            records.append(record)
        return {
            "inputs": [r["inputs"] for r in records],
            "data_samples": [r["data_samples"] for r in records],
        }


class TFDetectionInput:
    """Apply an optional native processor and pack one SavedModel invocation."""

    def __init__(self, *, spec, input_name=None, processor=None):
        self.spec, self.input_name, self.processor = spec, input_name, processor

    @contextmanager
    def inference_context(self, device: Any = None):
        import tensorflow as tf

        scope = (
            nullcontext() if device is None else tf.device(str(device).replace("cuda", "gpu", 1))
        )
        with scope:
            yield

    def __call__(self, images):
        import tensorflow as tf

        tensors = []
        for image in _images(images):
            tensor = tf.convert_to_tensor(np.asarray(image))
            if self.processor is not None:
                tensor = self.processor(tf.expand_dims(tensor, 0))[0]
                # Keras may run on PyTorch while the SavedModel expects TF.
                # Avoid implicit NumPy conversion of CUDA tensors in tf.stack.
                if not tf.is_tensor(tensor) and callable(getattr(tensor, "detach", None)):
                    tensor = tf.convert_to_tensor(tensor.detach().cpu().numpy())
            tensors.append(tensor)
        from ._inference import UnsupportedInference

        batch_size = self.spec.shape[0]
        if batch_size is not None and len(tensors) != batch_size:
            raise UnsupportedInference(
                f"This SavedModel signature requires a batch of {batch_size}; "
                f"received {len(tensors)} images"
            )
        if len({tuple(t.shape) for t in tensors}) != 1:
            raise UnsupportedInference(
                "Mixed-size TensorFlow inputs require a native resizing processor; "
                "this SavedModel cannot pack them into one inference call"
            )
        tensor = tf.ensure_shape(tf.cast(tf.stack(tensors), self.spec.dtype), self.spec.shape)
        return {self.input_name: tensor} if self.input_name is not None else tensor


class PaddleDetectionInput:
    """Run native sample/batch preprocessing and move feeds to model placement."""

    def __init__(self, *, sample_pipeline=None, batch_pipeline=None, preprocess=None):
        if (sample_pipeline is None) == (preprocess is None):
            raise ValueError("Supply either sample_pipeline or preprocess")
        self.sample_pipeline, self.batch_pipeline, self.preprocess = (
            sample_pipeline,
            batch_pipeline,
            preprocess,
        )

    @contextmanager
    def inference_context(self, *, dtype: Any = None):
        import paddle

        dtype_opt = str(dtype or "").lower()
        amp_ctx = (
            paddle.amp.auto_cast(enable=True, dtype="float16", level="O1")
            if dtype_opt == "float16"
            else nullcontext()
        )
        with paddle.no_grad(), amp_ctx:
            yield

    def __call__(self, images, *, model):
        import paddle

        records = []
        for image in _images(images):
            rgb = np.asarray(image)
            if self.sample_pipeline is not None:
                record = self.sample_pipeline(
                    {
                        "image": rgb.copy(),
                        "h": rgb.shape[0],
                        "w": rgb.shape[1],
                        "im_shape": np.asarray(rgb.shape[:2], np.float32),
                        "scale_factor": np.ones(2, np.float32),
                    }
                )
            else:
                pixels, info = self.preprocess(rgb)
                record = {**info, "image": pixels}
            records.append(record)
        if self.batch_pipeline is not None:
            batch = self.batch_pipeline(records)
        else:
            shapes = {np.asarray(record["image"]).shape for record in records}
            if len(shapes) != 1:
                raise ValueError("Mixed-size Paddle inputs require a native batch pipeline")
            batch = {
                key: np.stack([r[key] for r in records])
                for key in ("image", "im_shape", "scale_factor")
            }
        parameter = next(iter(model.parameters()), None)
        place = parameter.place if parameter is not None else None
        tensors = {key: paddle.to_tensor(value, place=place) for key, value in batch.items()}
        if parameter is not None and getattr(parameter, "dtype", None) is not None:
            tensors["image"] = tensors["image"].astype(parameter.dtype)
        return tensors


class HuggingFaceTensorInput:
    """Cast Hugging Face ``BatchFeature`` / dict tensors while preserving integer tokens."""

    def prepare_images(self, images: Any) -> list[Any]:
        """Validate and normalize image inputs for Hugging Face processors."""
        return _images(images)

    def model_device_dtype(self, model: Any) -> tuple[Any, Any]:
        return _torch_model_device_dtype(model)

    @contextmanager
    def inference_context(self, device: Any, dtype: Any):
        """Run inference with autocast for CUDA FP16/BF16 or CPU BF16."""
        import torch

        if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
            autocast = torch.amp.autocast("cuda", dtype=dtype)
        elif device.type == "cpu" and dtype == torch.bfloat16:
            autocast = torch.amp.autocast("cpu", dtype=torch.bfloat16)
        else:
            autocast = nullcontext()
        with torch.inference_mode(), autocast:
            yield

    def sync(self, tensor: Any, target_device: Any) -> Any:
        import torch

        if (
            isinstance(tensor, torch.Tensor)
            and hasattr(target_device, "type")
            and tensor.device != target_device
        ):
            return tensor.to(target_device, non_blocking=(target_device.type == "cuda"))
        return tensor

    def __call__(
        self,
        inputs: Any,
        *,
        model: Any = None,
        device: Any = None,
        dtype: Any = None,
    ) -> Any:
        import torch

        if device is None or dtype is None:
            m_dev, m_dtype = _torch_model_device_dtype(model)
            device = device or m_dev
            dtype = dtype or m_dtype
        dev = torch.device(device)
        is_cuda = dev.type == "cuda"
        target_float = (
            dtype
            if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            else torch.float32
        )

        if hasattr(inputs, "keys"):
            for key in list(inputs.keys()):
                val = inputs[key]
                if not isinstance(val, torch.Tensor):
                    continue
                if is_cuda and val.device.type == "cpu":
                    val = val.pin_memory()
                if val.is_floating_point():
                    inputs[key] = val.to(device=dev, dtype=target_float, non_blocking=is_cuda)
                else:
                    inputs[key] = val.to(device=dev, non_blocking=is_cuda)
        return inputs

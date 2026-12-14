"""Color metadata and lossless channel conversion at image boundaries."""

import cv2 as cv
import numpy as np
from PIL import Image


class _PixelArray(np.ndarray):
    """Carry explicit color and geometry metadata through NumPy operations."""

    def __array_finalize__(self, source):
        self._color_space = getattr(source, "_color_space", None)
        self._preprocessing_trace = list(getattr(source, "_preprocessing_trace", ()))


def _tag(array, color):
    result = np.asarray(array).view(_PixelArray)
    result._color_space = color.upper()
    return result


def _color(array):
    return getattr(array, "_color_space", None) or (
        "GRAY" if array.ndim == 2 or array.shape[-1] == 1
        else "RGBA" if array.shape[-1] == 4 else "RGB"
    )


def _convert(array, target, source=None):
    target = target.upper()
    source = (source or _color(array)).upper()
    if target not in {"RGB", "BGR", "RGBA", "BGRA", "GRAY", "HSV", "LAB", "HLS"}:
        raise ValueError(f"Unsupported target color: {target}")
    if source == target:
        return _tag(array, target)
    if (source, target) in {("RGB", "BGR"), ("BGR", "RGB")}:
        return _tag(array[..., ::-1], target)
    if (source, target) in {("RGBA", "BGRA"), ("BGRA", "RGBA")}:
        return _tag(array[..., [2, 1, 0, 3]], target)
    code = getattr(cv, f"COLOR_{source}2{target}", None)
    if code is None:
        rgb = _convert(array, "RGB", source)
        code = getattr(cv, f"COLOR_RGB2{target}", None)
        if code is None:
            raise ValueError(f"Unsupported color conversion: {source} -> {target}")
        array = rgb
    return _tag(cv.cvtColor(np.asarray(array), code), target)


def _pil(array, color="rgb"):
    target = color.upper()
    if target not in {"RGB", "RGBA"}:
        raise ValueError("PIL output color must be 'rgb' or 'rgba'")
    array = _convert(array, target)
    if array.dtype != np.uint8:
        raise TypeError("Multichannel PIL output requires uint8; explicitly cast/rescale the pixels first")
    return Image.fromarray(np.asarray(array))


def _validate_array(array):
    if array.dtype not in (np.uint8, np.float32):
        raise TypeError("Image arrays must have uint8 or float32 dtype")
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (1, 3, 4)):
        raise ValueError("Image arrays must be HW or HWC with 1, 3, or 4 channels")
    if not all(array.shape):
        raise ValueError("Image dimensions must be positive")

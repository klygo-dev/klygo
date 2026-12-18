import builtins
import importlib
import math
from numbers import Integral
import os
import re
import random
import tempfile
import threading
import uuid
import weakref
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union, Optional, Generator, Iterable, Callable, Iterator

import cv2 as cv
import numpy as np
from PIL import Image

from klygo.utils.progress import ProgressBar
from klygo.validators import validate_type, validate_count
from klygo import archive, files
from ._pixels import (
    _color,
    _convert,
    _decode_image_bytes,
    _from_pil,
    _pil,
    _read_exif_orientation,
    _read_image_size,
    _tag,
    _validate_array,
)


def _optional_torch(required: bool = False):
    """Load PyTorch only for explicit format conversion."""
    try:
        return importlib.import_module("torch")
    except ImportError as exc:
        if required:
            raise ImportError(
                "PyTorch conversion requires the 'torch' extra. "
                "Install it using 'pip install \"klygo[torch]\"'."
            ) from exc
        return None


IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

VIDEO_SUFFIXES = {
    ".avi",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".webm",
}


def _operation_size(operation: Any, size: Optional[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
    """Return lazy output dimensions for a known preprocessing operation."""
    if size is None or not getattr(operation, "changes_geometry", False):
        return size
    width, height = size
    params = operation.params
    if operation.name == "crop":
        left, top, right, bottom = params["box"]
        return max(0, right - left), max(0, bottom - top)
    if operation.name in ("resize", "thumbnail", "contain") and params.get("keep_ratio", operation.name != "resize"):
        target_width, target_height = params["size"]
        scale = min(target_width / max(1, width), target_height / max(1, height))
        return max(1, round(width * scale)), max(1, round(height * scale))
    if operation.name in ("resize", "fit", "cover", "letterbox", "center_crop"):
        return tuple(params["size"])
    if operation.name == "pad":
        padding = params["padding"]
        if isinstance(padding, int):
            left = top = right = bottom = padding
        elif len(padding) == 2:
            left = right = padding[0]
            top = bottom = padding[1]
        else:
            left, top, right, bottom = padding
        return width + left + right, height + top + bottom
    if operation.name in ("affine", "perspective", "warp") and params.get("size"):
        return tuple(params["size"])
    if operation.name == "transpose" and params.get("method") in (
        "rotate_90", "rotate_270", "transpose", "transverse",
    ):
        return height, width
    return None


# =========================================================================
# 0A. VideoReader: Smart Sequential & Random Access Video Seeker
# =========================================================================

def _is_capture_source(source: Any) -> bool:
    if isinstance(source, bool):
        raise TypeError("Camera indexes must be integers")
    if isinstance(source, Integral):
        if source < 0:
            raise ValueError("Camera indexes must be nonnegative")
        return True
    return isinstance(source, str) and (
        source.lower().startswith(("rtsp://", "rtmp://", "http://", "https://", "udp://", "tcp://"))
        or _is_pipeline(source)
    )


def _is_pipeline(source: str) -> bool:
    return "!" in source and bool(re.search(r"(?:^|\s|!)\s*appsink(?:\s|$)", source))


class VideoReader:
    """Read video frames through one reusable OpenCV capture.

    Parameters
    ----------
    path : int, str or pathlib.Path
        Existing video path, camera index, stream URL, or GStreamer pipeline.

    Returns
    -------
    VideoReader
        Open reader; call close() to release the capture.

    Raises
    ------
    FileNotFoundError
        The video is missing or unreadable."""

    def __init__(self, path: Union[int, str, Path], *, timeout: Optional[float] = None) -> None:
        self._timeout = timeout
        self._live = _is_capture_source(path)
        self.path = None if self._live else files.resolve(path)
        self._source = int(path) if isinstance(path, Integral) else path
        if not self._live and not files.exists(self.path):
            raise FileNotFoundError(f"Could not find video file: {self.path}")

        self._cap: Optional[cv.VideoCapture] = None
        self._current_pos: int = 0
        self._lock = threading.RLock()
        cap = self._open()
        try:
            self.total_frames = 0 if self._live else int(self._positive_property(cap, cv.CAP_PROP_FRAME_COUNT))
            self.capture_fps = self._positive_property(cap, cv.CAP_PROP_FPS)
            self.fps = self.capture_fps or 30.0
            self.width = int(self._positive_property(cap, cv.CAP_PROP_FRAME_WIDTH))
            self.height = int(self._positive_property(cap, cv.CAP_PROP_FRAME_HEIGHT))
        except BaseException:
            cap.release()
            raise
        if self._live:
            self._cap = cap
        else:
            cap.release()

    @staticmethod
    def _positive_property(cap, prop):
        value = float(cap.get(prop) or 0)
        return value if math.isfinite(value) and value > 0 else 0.0

    def _open(self):
        source = self._source if self._live else str(self.path)
        if self._live and isinstance(source, str) and _is_pipeline(source):
            cap = cv.VideoCapture(source, cv.CAP_GSTREAMER)
        elif self._live and isinstance(source, str) and self._timeout is not None:
            # FFmpeg and GStreamer accept these properties only at open time.
            # Keep the consumer deadline even on builds without these options.
            params = []
            for key in ("CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"):
                prop = getattr(cv, key, None)
                if prop is not None:
                    millis = max(1, math.ceil(min(self._timeout, 2147483) * 1000))
                    params.extend((prop, millis))
            try:
                cap = cv.VideoCapture(source, cv.CAP_ANY, params) if params else cv.VideoCapture(source)
            except (cv.error, TypeError):
                cap = cv.VideoCapture(source)
        else:
            cap = cv.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            if self._live:
                raise OSError("Could not open video capture source")
            raise FileNotFoundError(f"Could not open video file: {self.path}")
        return cap

    @property
    def cap(self) -> cv.VideoCapture:
        if getattr(self, "_live", False):
            if self._cap is None:
                raise ValueError("Video capture is closed")
            return self._cap
        if self._cap is None or not self._cap.isOpened():
            self._cap = self._open()
            self._current_pos = 0
        return self._cap

    def read_frame(self, index: int) -> Optional[np.ndarray]:
        """
        Read frame pixels at `index` using accurate frame seeking.
        """
        with self._lock:
            if getattr(self, "_live", False):
                if index < self._current_pos:
                    raise ValueError("Live video capture supports only forward reads")
                if self._cap is None:
                    return None
                try:
                    while self._current_pos <= index:
                        ok, frame = self._cap.read()
                        if not ok or frame is None:
                            self.close()
                            return None
                        self._current_pos += 1
                except BaseException:
                    self.close()
                    raise
                if not self.width or not self.height:
                    self.height, self.width = frame.shape[:2]
                return frame
            if index < 0 or (self.total_frames > 0 and index >= self.total_frames):
                return None

            c = self.cap
            # Nearby forward samples are cheaper to reach by advancing the
            # decoder than by seeking back to a keyframe for every sample.
            if 0 < index - self._current_pos <= 32:
                while self._current_pos < index:
                    if not c.grab():
                        break
                    self._current_pos += 1
            if self._current_pos != index:
                c.set(cv.CAP_PROP_POS_FRAMES, index)
                self._current_pos = index

            ret, frame = c.read()
            if ret:
                self._current_pos += 1
                return frame

            # Retry seek once if stream synchronization is lost.
            c.set(cv.CAP_PROP_POS_FRAMES, index)
            ret, frame = c.read()
            if ret:
                self._current_pos = index + 1
                return frame

            return None

    def close(self) -> None:
        if not hasattr(self, "_lock"):
            return
        with self._lock:
            capture, self._cap = self._cap, None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


# =========================================================================
# 0B. LazyImage: Zero-RAM URL/Path/Frame Proxy (PIL + NumPy Hybrid)
# =========================================================================

class LazyImage(Image.Image):
    """Represent source pixels without decoding them until requested.

    Parameters
    ----------
    source : str, pathlib.Path, or LazyImage
        Source file or another lazy frame reference.

    Returns
    -------
    LazyImage
        Lazy image proxy with conversion and crop methods."""

    def __init__(
        self,
        path: Union[str, Path, "LazyImage", None],
        crop_box: Optional[Tuple[int, int, int, int]] = None,
        frame_index: Optional[int] = None,
        reader: Optional[VideoReader] = None,
    ) -> None:
        self._im = None
        self._image: Optional[np.ndarray] = None
        self._capture_pixels: Optional[np.ndarray] = None
        self._capture_id: Optional[str] = None
        self._memory_id = f"memory:{uuid.uuid4().hex}"
        self._source_pixels = None
        self._source_color = "BGR"
        self._processed_cache: Optional[Any] = None
        self._cached_size: Optional[Tuple[int, int]] = None
        self._cached_mode: str = "RGB"
        self._instructions: List[Tuple[str, tuple, dict]] = []
        self._preprocessing_ops: List[Any] = []
        self._preprocessing_trace: List[Dict[str, Any]] = []
        self._preprocessing_original_size: Optional[Tuple[int, int]] = None

        if isinstance(path, LazyImage):
            self._path = path.path
            self._url = path.url
            self.frame_index = path.frame_index if frame_index is None else frame_index
            self.reader = path.reader if reader is None else reader
            self._capture_pixels = path._capture_pixels
            self._memory_id = path._memory_id
            self._source_pixels = path._source_pixels
            self._source_color = path._source_color
            self._capture_id = path._capture_id
            self._instructions = list(path._instructions)
            self._preprocessing_ops = list(path._preprocessing_ops)
            self._preprocessing_trace = [dict(item) for item in path._preprocessing_trace]
            self._preprocessing_original_size = path._preprocessing_original_size
            self._cached_mode = path._cached_mode
            self._cached_size = path._cached_size
            if path.crop_box is not None and crop_box is not None:
                ox1, oy1, _, _ = path.crop_box
                x1, y1, x2, y2 = crop_box
                self._crop_box = (ox1 + x1, oy1 + y1, ox1 + x2, oy1 + y2)
            else:
                self._crop_box = crop_box or path.crop_box
        elif isinstance(path, (Image.Image, np.ndarray)):
            if isinstance(path, np.ndarray):
                _validate_array(path)
                origin = getattr(path, "path", None) or getattr(path, "filename", None)
                self._source_pixels = path
                self._source_color = _color(path)
                self._cached_size = (path.shape[1], path.shape[0])
            else:
                origin = getattr(path, "path", None) or getattr(path, "filename", None)
                normalized = _from_pil(path)
                self._source_pixels = normalized
                self._source_color = _color(normalized)
                self._cached_size = (normalized.shape[1], normalized.shape[0])
            self._path = files.path(origin) if isinstance(origin, (str, os.PathLike)) else None
            self._url = str(self._path) if self._path is not None else ""
            self.frame_index = frame_index
            self.reader = reader
            self._crop_box = crop_box
            self._cached_mode = "L" if self._source_color == "GRAY" else ("RGBA" if self._source_color in ("RGBA", "BGRA") else "RGB")
        else:
            if path is not None and not isinstance(path, (str, os.PathLike)):
                raise TypeError("Image source must be a path, PIL image, NumPy array, or LazyImage")
            self._path = files.resolve(path) if path is not None else None
            self._url = str(self._path) if self._path is not None else ""
            self.frame_index = frame_index
            self.reader = reader
            self._crop_box = tuple(int(x) for x in crop_box) if crop_box is not None else None

    @classmethod
    def _from_capture(cls, source, frame, frame_index, capture_id):
        image = cls(None, frame_index=frame_index)
        image._url = str(source)
        image._capture_pixels = frame
        image._capture_id = capture_id
        image._cached_size = (frame.shape[1], frame.shape[0])
        return image

    @property
    def path(self) -> Optional[Path]:
        """Path to source image or video file."""
        return self._path

    @path.setter
    def path(self, new_path: Union[str, Path]) -> None:
        self._path = files.resolve(new_path)
        self._url = str(self._path)
        self._image = None
        self._source_pixels = None
        self._capture_pixels = None
        self._capture_id = None
        self._processed_cache = None
        self._cached_size = None

    @property
    def url(self) -> str:
        """Source image or video URL/path."""
        return self._url

    @url.setter
    def url(self, new_url: Union[str, Path]) -> None:
        self.path = new_url

    @property
    def crop_box(self) -> Optional[Tuple[int, int, int, int]]:
        """Bounding box crop coordinates (xmin, ymin, xmax, ymax)."""
        return self._crop_box

    @crop_box.setter
    def crop_box(self, box: Optional[Tuple[int, int, int, int]]) -> None:
        self._crop_box = tuple(int(x) for x in box) if box is not None else None
        self._image = None
        self._processed_cache = None
        self._cached_size = None

    @property
    def _is_video_frame(self) -> bool:
        """An image's position in a sampled list does not make it a video."""
        return (
            self.frame_index is not None
            and self._source_pixels is None
            and (self.reader is not None or (
                self.path is not None and self.path.suffix.lower() in VIDEO_SUFFIXES
            ))
        )

    def _load_array(self, cache: bool = True) -> np.ndarray:
        """Materialize source pixels as a tagged NumPy array without intermediate PIL decoding."""
        if self._image is not None:
            if isinstance(self._image, np.ndarray):
                return (
                    _tag(self._image, self._source_color)
                    if getattr(self._image, "_color_space", None) is None
                    else self._image
                )
            return _from_pil(self._image)

        if self._source_pixels is not None:
            result = (
                _from_pil(self._source_pixels)
                if isinstance(self._source_pixels, Image.Image)
                else _tag(self._source_pixels, self._source_color)
            )
            if self.crop_box is not None:
                from klygo.preprocessing._builtin_exec import _crop

                result = _tag(_crop(result, self.crop_box), _color(result))
        elif self._capture_pixels is not None or self._is_video_frame:
            frame = self._capture_pixels
            if frame is None:
                if self.reader is None:
                    self.reader = VideoReader(self.path)
                frame = self.reader.read_frame(self.frame_index)
            if frame is None:
                raise IndexError(f"Could not read frame {self.frame_index} from video {self.path}")
            if self.crop_box is not None:
                x1, y1, x2, y2 = self.crop_box
                h_max, w_max = frame.shape[:2]
                frame = frame[max(0, y1):min(h_max, y2), max(0, x1):min(w_max, x2)]
            color = "GRAY" if frame.ndim == 2 else "BGRA" if frame.shape[-1] == 4 else "BGR"
            result = _tag(frame, color)
        else:
            if self.path is None or not files.exists(self.path):
                raise FileNotFoundError(f"Could not read image file: {self.path}")
            raw_bytes = files.path(self.path).read_bytes()
            try:
                result = _decode_image_bytes(raw_bytes)
            except Exception as exc:
                raise FileNotFoundError(f"Could not decode image file: {self.path}") from exc
            if self.crop_box is not None:
                x1, y1, x2, y2 = self.crop_box
                h_max, w_max = result.shape[:2]
                result = _tag(result[max(0, y1):min(h_max, y2), max(0, x1):min(w_max, x2)], _color(result))

        src_color = _color(result)
        self._source_color = src_color
        if cache:
            self._image = result
            if not self._preprocessing_ops:
                self._cached_size = (int(result.shape[1]), int(result.shape[0]))
                self._cached_mode = "L" if src_color == "GRAY" else ("RGBA" if src_color in ("RGBA", "BGRA") else "RGB")
        return result

    def load(self, *args: Any, **kwargs: Any) -> Any:
        """Removed compatibility method; call to_array() or to_pil() instead."""
        raise AttributeError("LazyImage.load() was removed; use to_array() or to_pil() instead")

    def unload(self) -> None:
        """Release pixel memory and revert proxy to unloaded state."""
        self._image = None
        self._processed_cache = None

    @property
    def is_loaded(self) -> bool:
        """Check whether pixel data is currently loaded in memory."""
        return self._image is not None

    @property
    def image(self) -> np.ndarray:
        """Access or assign underlying NumPy pixel image data."""
        return self._load_array(cache=True)

    @image.setter
    def image(self, value: Union[Image.Image, np.ndarray, "LazyImage"]) -> None:
        self._processed_cache = None
        if isinstance(value, LazyImage):
            cloned = LazyImage(value)
            self.__dict__.update(cloned.__dict__)
            self._image = value._load_array(cache=False)
        elif isinstance(value, Image.Image):
            normalized = _from_pil(value)
            self._source_pixels = normalized
            self._source_color = _color(normalized)
            self._image = normalized
            self._cached_size = (int(normalized.shape[1]), int(normalized.shape[0]))
            self._cached_mode = "L" if self._source_color == "GRAY" else self._source_color
            self._crop_box = None
        elif isinstance(value, np.ndarray):
            _validate_array(value)
            self._source_pixels = value
            self._source_color = _color(value)
            self._image = _tag(value, self._source_color)
            self._cached_size = (value.shape[1], value.shape[0])
            self._crop_box = None
        else:
            raise TypeError(f"Expected PIL.Image.Image, np.ndarray, or LazyImage, got {type(value)}")

    @property
    def im(self):
        return self.to_pil().im

    @property
    def info(self) -> dict:
        return getattr(self.to_pil(), "info", {})

    @property
    def format(self) -> Optional[str]:
        return getattr(self.to_pil(), "format", None)

    @property
    def palette(self):
        return getattr(self.to_pil(), "palette", None)

    @property
    def size(self) -> Tuple[int, int]:
        """Dimensions (width, height) following PIL convention without decoding pixels."""
        if self._cached_size is not None:
            return self._cached_size
        if self._capture_pixels is not None:
            height, width = self._capture_pixels.shape[:2]
            self._cached_size = (width, height)
            return self._cached_size
        if self.crop_box is not None:
            return (max(0, self.crop_box[2] - self.crop_box[0]), max(0, self.crop_box[3] - self.crop_box[1]))
        if self._image is not None:
            if isinstance(self._image, Image.Image):
                self._cached_size = self._image.size
            else:
                self._cached_size = (self._image.shape[1], self._image.shape[0])
            return self._cached_size
        if self._is_video_frame:
            if self.reader is not None:
                self._cached_size = (self.reader.width, self.reader.height)
                return self._cached_size
            try:
                self.reader = VideoReader(self.path)
                self._cached_size = (self.reader.width, self.reader.height)
                return self._cached_size
            except Exception:
                return (0, 0)
        if self.path is not None:
            fast_size = _read_image_size(self.path)
            if fast_size is not None:
                self._cached_size = fast_size
                return self._cached_size
        try:
            with Image.open(self.path) as im:
                w, h = im.size
                exif = im.getexif()
                if exif and exif.get(274) in (5, 6, 7, 8):
                    w, h = h, w
                self._cached_size = (w, h)
                self._cached_mode = im.mode
                return self._cached_size
        except Exception:
            return (0, 0)

    @property
    def width(self) -> int:
        return self.size[0]

    @property
    def height(self) -> int:
        return self.size[1]

    @property
    def shape(self) -> Tuple[int, ...]:
        """Dimensions (height, width, channels) following NumPy ndarray convention."""
        if self.mode in ("L", "1", "I", "F"):
            return (self.height, self.width)
        elif self.mode == "RGBA":
            return (self.height, self.width, 4)
        return (self.height, self.width, 3)

    @property
    def dtype(self) -> np.dtype:
        """NumPy data type (uint8)."""
        dtype = self._source_pixels.dtype if isinstance(self._source_pixels, np.ndarray) else np.dtype("uint8")
        for operation in self._preprocessing_ops:
            if operation.name == "cast":
                dtype = np.dtype(operation.params["dtype"])
            elif operation.name in ("rescale", "normalize"):
                dtype = np.dtype("float32")
        return dtype

    @property
    def mode(self) -> str:
        return self._cached_mode

    def to_pil(self, cache: bool = False, *, color: Optional[str] = None) -> Image.Image:
        """Materialize PIL pixels at the boundary without silently quantizing floats or 16-bit."""
        value = self._execute_preprocessing(cache=cache)
        if isinstance(value, Image.Image):
            if color is None:
                return value if cache else value.copy()
            target = "L" if color.lower() in ("gray", "l") else color.upper()
            if target not in ("RGB", "RGBA", "L"):
                raise ValueError("PIL output color must be 'rgb', 'rgba', or 'gray'")
            return value if cache and value.mode == target else value.convert(target)
        return _pil(value, color)

    def to_array(self, cache: bool = False, *, color: Optional[str] = "bgr") -> np.ndarray:
        """Materialize the requested BGR/RGB/BGRA/RGBA/GRAY channel order (or actual color if None)."""
        value = self._execute_preprocessing(cache=cache)
        if isinstance(value, Image.Image):
            value = _from_pil(value)
        if color is None:
            return _tag(value, _color(value))
        return _convert(value, color)

    def original(self) -> "LazyImage":
        """Return a lazy proxy to the original source without queued preprocessing."""
        if self._capture_pixels is not None:
            orig = LazyImage._from_capture(
                self._url, self._capture_pixels, self.frame_index, self._capture_id
            )
            orig._memory_id = self._memory_id
            return orig
        if self._source_pixels is not None:
            orig = LazyImage(self._source_pixels, frame_index=self.frame_index, reader=self.reader)
            orig._source_color = self._source_color
            orig._memory_id = self._memory_id
            if self._path is not None:
                orig._path = self._path
                orig._url = self._url
            return orig
        orig = LazyImage(self._path, frame_index=self.frame_index, reader=self.reader)
        orig._url = self._url
        orig._memory_id = self._memory_id
        # hasattr would fall through to PIL and reopen an exhausted video.
        if "_temp_dir" in vars(self):
            orig._temp_dir = self._temp_dir
        return orig

    def _execute_preprocessing(self, cache: bool = False) -> Any:
        """Decode and apply queued operations on NumPy pixels, reusing the result when cached."""
        if cache and self._processed_cache is not None:
            return self._processed_cache
        result: Any = self._load_array(cache=cache)

        for op, args, kwargs in self._instructions:
            if not isinstance(result, Image.Image):
                result = _pil(result)
            result = getattr(result, op)(*args, **kwargs)

        if self._preprocessing_ops:
            from klygo.preprocessing.core import execute_pipeline

            trace: List[Dict[str, Any]] = []
            compat_pil = self._source_pixels is None
            result, trace = execute_pipeline(
                result,
                self._preprocessing_ops,
                trace,
                compat_pil_first_custom=compat_pil,
            )
            self._preprocessing_trace = trace
            if isinstance(result, Image.Image):
                self._cached_size = result.size
                self._cached_mode = result.mode
                try:
                    result._preprocessing_trace = list(self._preprocessing_trace)
                except Exception:
                    pass
            elif isinstance(result, np.ndarray) and result.ndim >= 2:
                self._cached_size = (int(result.shape[1]), int(result.shape[0]))
                res_color = _color(result)
                self._cached_mode = "L" if res_color == "GRAY" else ("RGBA" if res_color in ("RGBA", "BGRA") else "RGB")
        else:
            self._preprocessing_trace = []
        if cache:
            self._processed_cache = result
        return result

    def transform(self, operation_or_pipeline: Any) -> "LazyImage":
        """Apply a callable transform or pipeline to this image lazily."""
        if callable(operation_or_pipeline):
            return operation_or_pipeline(self)
        from klygo.preprocessing import apply

        return apply(self, operation_or_pipeline)

    @property
    def trace(self) -> List[Dict[str, Any]]:
        return [dict(item) for item in self._preprocessing_trace]

    def lazy_crop(self, box: Tuple[int, int, int, int]) -> "LazyImage":
        """
        Zero-RAM Lazy Cropping: Create a cropped sub-image proxy without allocating pixels.
        Only crop coordinates and source image references are recorded.
        """
        if self._preprocessing_ops:
            from klygo.preprocessing import crop

            return crop(box)(self)
        return LazyImage(
            self,
            crop_box=box,
            frame_index=self.frame_index,
            reader=self.reader,
        )

    def crop(self, *args, lazy: Optional[bool] = None, **kwargs) -> Union["LazyImage", Image.Image]:
        """
        Crop image.

        By default operates via Zero-RAM lazy cropping: returns a new LazyImage
        maintaining URL/path/frame_index without decoding pixels into RAM.
        When lazy=False is explicitly specified, materializes and returns a PIL Image.
        """
        if lazy is False:
            return self.to_pil().crop(*args, **kwargs)

        box = None
        if len(args) == 1 and isinstance(args[0], (tuple, list)):
            box = tuple(int(x) for x in args[0])
        elif len(args) == 4:
            box = tuple(int(x) for x in args)
        elif "box" in kwargs:
            box = tuple(int(x) for x in kwargs["box"])

        if box is not None and len(box) == 4:
            if self._preprocessing_ops:
                from klygo.preprocessing import crop

                return crop(box)(self)
            return self.lazy_crop(box)

        return self.to_pil().crop(*args, **kwargs)

    def __array__(self, dtype=None, copy=None) -> np.ndarray:
        """Support automatic conversion via np.array(lazy_img)."""
        arr = self.to_array()
        if dtype is not None and np.dtype(dtype) != arr.dtype:
            if copy is False:
                raise ValueError("The requested dtype requires a copy")
            return arr.astype(dtype)
        return arr.copy() if copy is True else arr

    @property
    def __array_interface__(self):
        # Pillow's inherited interface would force float pixels through PIL.
        raise AttributeError("__array_interface__")

    def __getattr__(self, name: str) -> Any:
        """Forward PIL attribute and method lookups to the materialized PIL image."""
        if name in {"__array_interface__", "__array_struct__"}:
            raise AttributeError(name)
        loaded = self.to_pil()
        return getattr(loaded, name)

    def tobytes(self, *args: Any, **kwargs: Any) -> bytes:
        """Return raw pixel bytes without going through PIL.Image.load()."""
        if args or kwargs:
            return self.to_pil().tobytes(*args, **kwargs)
        return self.to_array().tobytes()

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if isinstance(other, LazyImage):
            if (
                self.path is not None
                and self.path == other.path
                and self.frame_index == other.frame_index
                and self.crop_box == other.crop_box
                and not self._instructions
                and not other._instructions
                and not self._preprocessing_ops
                and not other._preprocessing_ops
                and self._source_pixels is None
                and other._source_pixels is None
            ):
                return True
            return np.array_equal(self.to_array(), other.to_array())
        if isinstance(other, Image.Image):
            return self.to_pil() == other
        return False

    def __fspath__(self) -> str:
        if self.path is None:
            raise TypeError("This frame has no filesystem path")
        return str(self.path)

    def __str__(self) -> str:
        return self.url

    def __repr__(self) -> str:
        status = "loaded" if self._image is not None else "unloaded"
        w, h = self.size
        crop_info = f" crop={self.crop_box}" if self.crop_box is not None else ""
        frame_info = f" frame={self.frame_index}" if self.frame_index is not None else ""
        return f"<LazyImage [{status}] url='{files.name(self.path)}'{frame_info}{crop_info} size=({w}, {h})>"



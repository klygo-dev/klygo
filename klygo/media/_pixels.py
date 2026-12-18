"""Color metadata, OpenCV decoding, and lossless channel conversion at image boundaries."""

import struct
from typing import Optional

import cv2 as cv
import numpy as np
from PIL import Image

_SUPPORTED_DTYPES = (np.uint8, np.uint16, np.float32, np.float64)


class _PixelArray(np.ndarray):
    """Carry explicit color and geometry metadata through NumPy operations."""

    def __array_finalize__(self, source):
        self._color_space = getattr(source, "_color_space", None)
        self._preprocessing_trace = list(getattr(source, "_preprocessing_trace", ()))


def _tag(array, color, trace=None):
    result = np.asarray(array).view(_PixelArray)
    result._color_space = color.upper()
    if trace is not None:
        result._preprocessing_trace = list(trace)
    elif hasattr(array, "_preprocessing_trace"):
        result._preprocessing_trace = list(getattr(array, "_preprocessing_trace", ()))
    return result


def _color(array):
    return getattr(array, "_color_space", None) or (
        "GRAY" if array.ndim == 2 or array.shape[-1] == 1
        else "RGBA" if array.shape[-1] == 4 else "RGB"
    )


def _from_pil(image: Image.Image) -> _PixelArray:
    """Normalize a PIL image into a tagged NumPy array without mutating the source."""
    mode = image.mode
    if mode == "RGB":
        return _tag(np.asarray(image), "RGB")
    if mode == "RGBA":
        return _tag(np.asarray(image), "RGBA")
    if mode == "L":
        return _tag(np.asarray(image), "GRAY")
    if mode in ("I;16", "I;16B", "I;16L", "I;16N"):
        return _tag(np.asarray(image, dtype=np.uint16), "GRAY")
    if mode == "F":
        return _tag(np.asarray(image, dtype=np.float32), "GRAY")
    if mode in ("PA", "LA") or (mode == "P" and "transparency" in image.info):
        return _tag(np.asarray(image.convert("RGBA")), "RGBA")
    return _tag(np.asarray(image.convert("RGB")), "RGB")


def _read_exif_orientation(data: bytes) -> int:
    """Read EXIF orientation tag (274) from JPEG/TIFF header bytes without decoding pixels."""
    if len(data) < 12:
        return 1

    def _parse_tiff(tiff: bytes) -> int:
        if len(tiff) < 8:
            return 1
        if tiff[:2] == b"II":
            endian = "<"
        elif tiff[:2] == b"MM":
            endian = ">"
        else:
            return 1
        if struct.unpack_from(endian + "H", tiff, 2)[0] != 42:
            return 1
        ifd_offset = struct.unpack_from(endian + "I", tiff, 4)[0]
        if ifd_offset + 2 > len(tiff):
            return 1
        count = struct.unpack_from(endian + "H", tiff, ifd_offset)[0]
        pos = ifd_offset + 2
        for _ in range(count):
            if pos + 12 > len(tiff):
                break
            tag, typ, num = struct.unpack_from(endian + "HHI", tiff, pos)
            if tag == 274 and typ == 3 and num == 1:
                return int(struct.unpack_from(endian + "H", tiff, pos + 8)[0])
            pos += 12
        return 1

    if data[:2] in (b"II", b"MM"):
        return _parse_tiff(data)
    if data[:2] != b"\xff\xd8":
        return 1

    pos = 2
    length = len(data)
    while pos + 4 <= length:
        if data[pos] != 0xFF:
            break
        while pos < length and data[pos] == 0xFF:
            pos += 1
        if pos >= length:
            break
        marker = data[pos]
        pos += 1
        if marker in (0xD9, 0xDA):  # EOI or SOS
            break
        if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
            continue
        if pos + 2 > length:
            break
        seg_len = struct.unpack_from(">H", data, pos)[0]
        if seg_len < 2 or pos + seg_len > length:
            break
        if marker == 0xE1 and data[pos + 2:pos + 8] == b"Exif\x00\x00":
            return _parse_tiff(data[pos + 8:pos + seg_len])
        pos += seg_len
    return 1


def _apply_exif_orientation(array: np.ndarray, orientation: int) -> np.ndarray:
    """Apply EXIF orientation (1..8) directly on a NumPy image array via OpenCV."""
    if orientation == 2:
        return cv.flip(array, 1)
    if orientation == 3:
        return cv.rotate(array, cv.ROTATE_180)
    if orientation == 4:
        return cv.flip(array, 0)
    if orientation == 5:
        return cv.flip(cv.rotate(array, cv.ROTATE_90_CLOCKWISE), 1)
    if orientation == 6:
        return cv.rotate(array, cv.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv.flip(cv.rotate(array, cv.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orientation == 8:
        return cv.rotate(array, cv.ROTATE_90_COUNTERCLOCKWISE)
    return array


def _read_image_size(path) -> Optional[tuple[int, int]]:
    """Read (width, height) with EXIF orientation from image headers without PIL."""
    try:
        with open(path, "rb") as stream:
            head = stream.read(65536)
    except OSError:
        return None
    if len(head) < 24:
        return None

    # PNG: signature + IHDR
    if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
        w, h = struct.unpack_from(">II", head, 16)
        return (int(w), int(h))

    # BMP
    if head[:2] == b"BM" and len(head) >= 26:
        w, h = struct.unpack_from("<ii", head, 18)
        return (abs(int(w)), abs(int(h)))

    # JPEG: parse EXIF APP1 orientation + SOF marker in one pass
    if head[:2] == b"\xff\xd8":
        pos = 2
        length = len(head)
        orientation = 1
        while pos + 4 <= length:
            if head[pos] != 0xFF:
                break
            while pos < length and head[pos] == 0xFF:
                pos += 1
            if pos >= length:
                break
            marker = head[pos]
            pos += 1
            if marker in (0xD9, 0xDA):
                break
            if marker in (0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8):
                continue
            if pos + 2 > length:
                break
            seg_len = struct.unpack_from(">H", head, pos)[0]
            if seg_len < 2 or pos + seg_len > length:
                break
            if marker == 0xE1 and head[pos + 2:pos + 8] == b"Exif\x00\x00":
                orientation = _read_exif_orientation(head)
            elif marker in (
                0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
            ):
                if pos + 7 <= length:
                    h, w = struct.unpack_from(">HH", head, pos + 3)
                    return (int(h), int(w)) if orientation in (5, 6, 7, 8) else (int(w), int(h))
            pos += seg_len
        return None

    # WebP (RIFF....WEBP)
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP" and len(head) >= 30:
        chunk = head[12:16]
        if chunk == b"VP8 " and head[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack_from("<HH", head, 26)
            return (int(w & 0x3FFF), int(h & 0x3FFF))
        if chunk == b"VP8L" and head[20] == 0x2F:
            bits = struct.unpack_from("<I", head, 21)[0]
            return (int((bits & 0x3FFF) + 1), int(((bits >> 14) & 0x3FFF) + 1))
        if chunk == b"VP8X" and len(head) >= 30:
            w = 1 + int.from_bytes(head[24:27], "little")
            h = 1 + int.from_bytes(head[27:30], "little")
            return (w, h)
    return None


def _decode_image_bytes(data: bytes) -> _PixelArray:
    """Decode encoded image bytes with OpenCV preserving depth, alpha, and EXIF orientation."""
    buf = np.frombuffer(data, dtype=np.uint8)
    arr = cv.imdecode(buf, cv.IMREAD_UNCHANGED)
    if arr is None:
        raise ValueError("OpenCV failed to decode image bytes")
    orientation = _read_exif_orientation(data)
    if orientation != 1:
        arr = _apply_exif_orientation(arr, orientation)
    if arr.ndim == 2:
        return _tag(arr, "GRAY")
    if arr.shape[-1] == 1:
        return _tag(arr[..., 0], "GRAY")
    if arr.shape[-1] == 4:
        return _tag(arr, "BGRA")
    return _tag(arr, "BGR")


def _convert_float64(array: np.ndarray, source: str, target: str) -> np.ndarray:
    """Handle color conversions for float64 arrays where OpenCV cvtColor is unavailable."""
    raw = np.asarray(array, dtype=np.float64)
    if source == "GRAY":
        if target in ("RGB", "BGR"):
            return np.repeat(raw[..., None], 3, axis=-1) if raw.ndim == 2 else np.repeat(raw, 3, axis=-1)
        if target in ("RGBA", "BGRA"):
            rgb = np.repeat(raw[..., None], 3, axis=-1) if raw.ndim == 2 else np.repeat(raw, 3, axis=-1)
            alpha = np.ones(rgb.shape[:2] + (1,), dtype=np.float64)
            return np.concatenate((rgb, alpha), axis=-1)
    if target == "GRAY":
        rgb = raw if source == "RGB" else raw[..., :3] if source == "RGBA" else raw[..., ::-1] if source == "BGR" else raw[..., [2, 1, 0]]
        return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if source in ("RGBA", "BGRA") and target in ("RGB", "BGR"):
        rgb = raw[..., :3]
        return rgb if source[:3] == target else rgb[..., ::-1]
    if source in ("RGB", "BGR") and target in ("RGBA", "BGRA"):
        base = raw if source == target[:3] else raw[..., ::-1]
        alpha = np.ones(base.shape[:2] + (1,), dtype=np.float64)
        return np.concatenate((base, alpha), axis=-1)
    raise ValueError(f"Unsupported float64 color conversion: {source} -> {target}")


def _convert(array, target, source=None):
    target = target.upper()
    if target == "L":
        target = "GRAY"
    source = (source or _color(array)).upper()
    if source == "L":
        source = "GRAY"
    trace = getattr(array, "_preprocessing_trace", None)
    if target not in {"RGB", "BGR", "RGBA", "BGRA", "GRAY", "HSV", "LAB", "HLS"}:
        raise ValueError(f"Unsupported target color: {target}")
    if source == target:
        return _tag(array, target, trace=trace)
    if (source, target) in {("RGB", "BGR"), ("BGR", "RGB")}:
        return _tag(array[..., ::-1], target, trace=trace)
    if (source, target) in {("RGBA", "BGRA"), ("BGRA", "RGBA")}:
        return _tag(array[..., [2, 1, 0, 3]], target, trace=trace)
    if np.asarray(array).dtype == np.float64:
        return _tag(_convert_float64(array, source, target), target, trace=trace)
    code = getattr(cv, f"COLOR_{source}2{target}", None)
    if code is None:
        rgb = _convert(array, "RGB", source)
        code = getattr(cv, f"COLOR_RGB2{target}", None)
        if code is None:
            raise ValueError(f"Unsupported color conversion: {source} -> {target}")
        array = rgb
    return _tag(cv.cvtColor(np.asarray(array), code), target, trace=trace)


def _pil(array, color: Optional[str] = None) -> Image.Image:
    """Convert a NumPy pixel array to PIL at the boundary without silent loss."""
    src_color = _color(array).upper()
    if color is None:
        if src_color in ("RGBA", "BGRA"):
            target = "RGBA"
        elif src_color in ("GRAY", "L"):
            target = "GRAY"
        else:
            target = "RGB"
    else:
        target = color.upper()
        if target == "L":
            target = "GRAY"
        if target not in {"RGB", "RGBA", "GRAY"}:
            raise ValueError("PIL output color must be 'rgb', 'rgba', or 'gray'")

    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        raise TypeError(
            f"PIL output requires uint8 pixels (got {arr.dtype}); "
            "explicitly rescale/cast the pixels before converting to PIL"
        )
    if color is None and src_color in ("RGBA", "BGRA") and target == "RGB":
        raise ValueError("Alpha channel would be dropped; pass color='rgb' explicitly or use color='rgba'")
    converted = _convert(array, target)
    return Image.fromarray(np.asarray(converted))


def _validate_array(array):
    if array.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(
            f"Image arrays must have one of {[np.dtype(d).name for d in _SUPPORTED_DTYPES]} dtypes, "
            f"got {array.dtype}"
        )
    if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[-1] not in (1, 3, 4)):
        raise ValueError("Image arrays must be HW or HWC with 1, 3, or 4 channels")
    if not all(array.shape):
        raise ValueError("Image dimensions must be positive")

"""NumPy/OpenCV execution of lazy image operations without tensor dependencies."""
from typing import Any

import cv2 as cv
import numpy as np
from scipy import ndimage

from klygo.media._pixels import _color, _convert, _tag
from .core import Compose, execute_operation


def _kernel(value):
    return np.ones((value, value), np.uint8) if isinstance(value, int) else np.asarray(value, np.uint8)


def _resolve_other(value):
    from .core import materialize
    return materialize(value, "array") if type(value).__name__ == "LazyImage" else value if isinstance(value, np.ndarray) else np.asarray(value)


def _interpolation(name):
    choices = {"nearest": cv.INTER_NEAREST, "bilinear": cv.INTER_LINEAR,
               "bicubic": cv.INTER_CUBIC, "lanczos": cv.INTER_LANCZOS4, "area": cv.INTER_AREA}
    if name not in choices:
        raise ValueError(f"Unsupported interpolation: {name}")
    return choices[name]


def _crop(array, box):
    left, top, right, bottom = map(int, box)
    if right <= left or bottom <= top:
        raise ValueError("Crop width and height must be positive")
    result = np.zeros((bottom-top, right-left) + array.shape[2:], dtype=array.dtype)
    x1, y1, x2, y2 = max(left, 0), max(top, 0), min(right, array.shape[1]), min(bottom, array.shape[0])
    if x2 > x1 and y2 > y1:
        result[y1-top:y2-top, x1-left:x2-left] = array[y1:y2, x1:x2]
    return result


def _finish(result, source):
    if source.dtype == np.uint8:
        return np.clip(result, 0, 255).astype(np.uint8)
    return np.asarray(result, dtype=source.dtype)


def _uint8(array, name):
    if array.dtype != np.uint8:
        raise TypeError(f"{name} requires uint8 pixels; explicitly rescale/cast first")
    return array


def _fill_for_color(fill, color):
    """Align RGB/RGBA fill tuples with BGR/BGRA OpenCV arrays."""
    if isinstance(fill, (tuple, list)):
        if color == "BGR" and len(fill) == 3:
            return (fill[2], fill[1], fill[0])
        if color == "BGRA" and len(fill) == 4:
            return (fill[2], fill[1], fill[0], fill[3])
        if color == "BGRA" and len(fill) == 3:
            return (fill[2], fill[1], fill[0], 255)
    return fill


def execute_builtin(value: Any, operation, trace, *, rng=None):
    """Execute one operation, recording actual geometry and explicit color."""
    from .core import _to_array
    from .transforms import _trace
    name, p = operation.name, operation.params
    random = rng if rng is not None else np.random.default_rng()
    array = _to_array(value)
    color = _color(array)
    h, w = array.shape[:2]
    before = (w, h)
    result = None

    def geometry(pixels, **details):
        _trace(trace, operation, before, (pixels.shape[1], pixels.shape[0]), **details)
        if name == "random_flip" and trace:
            trace[-1]["name"] = "flip"
        return pixels

    def resize(size, interpolation="bilinear"):
        if min(size) <= 0:
            raise ValueError("Resize dimensions must be positive")
        return cv.resize(np.asarray(array), tuple(map(int, size)), interpolation=_interpolation(interpolation))

    if name in ("crop", "center_crop", "random_crop"):
        if name == "crop":
            box = p["box"]
        else:
            tw, th = p["size"]
            left, top = (w-tw)//2, (h-th)//2
            if name == "random_crop":
                left = int(random.integers(0, max(0, w-tw)+1))
                top = int(random.integers(0, max(0, h-th)+1))
            box = (left, top, left+tw, top+th)
        result = geometry(_crop(array, box), box=box)
    elif name in ("resize", "random_resize", "fit", "letterbox"):
        if name == "random_resize":
            target = tuple(int(random.integers(lo, hi+1)) for lo, hi in zip(p["min_size"], p["max_size"]))
        else:
            target = p["size"]
        size = target
        if name in ("fit", "letterbox") or p.get("keep_ratio"):
            ratio = (max if name == "fit" else min)(target[0]/w, target[1]/h)
            size = (max(1, round(w*ratio)), max(1, round(h*ratio)))
        resized = resize(size, p.get("interpolation", "bilinear"))
        sx, sy = size[0]/w, size[1]/h
        if name == "fit":
            cx, cy = p["centering"]
            if not 0 <= cx <= 1 or not 0 <= cy <= 1:
                raise ValueError("centering values must be in [0, 1]")
            left, top = round((size[0]-target[0])*cx), round((size[1]-target[1])*cy)
            result = geometry(_crop(resized, (left, top, left+target[0], top+target[1])), scale=(sx, sy), crop=(left, top))
        elif name == "letterbox":
            stride = p.get("stride")
            if stride is not None and (isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0):
                raise ValueError("stride must be a positive integer")
            output = tuple(int(np.ceil(v/stride)*stride) for v in target) if stride else target
            left, top = (output[0]-size[0])//2, (output[1]-size[1])//2
            padding = (left, top, output[0]-size[0]-left, output[1]-size[1]-top)
            result = geometry(cv.copyMakeBorder(resized, padding[1], padding[3], padding[0], padding[2], cv.BORDER_CONSTANT, value=_fill_for_color(p["color"], color)), scale=(sx, sy), padding=padding)
        else:
            result = geometry(resized, scale=(sx, sy))
    elif name == "pad":
        padding = p["padding"]
        if isinstance(padding, int):
            padding = (padding,)*4
        elif len(padding) == 2:
            padding = (*padding, *padding)
        if min(padding) < 0:
            raise ValueError("Padding must be nonnegative")
        left, top, right, bottom = padding
        result = geometry(cv.copyMakeBorder(np.asarray(array), top, bottom, left, right, cv.BORDER_CONSTANT, value=_fill_for_color(p["color"], color)), padding=padding)
    elif name in ("flip", "random_flip"):
        if name == "random_flip" and random.random() >= p["probability"]:
            result = array
        else:
            result = array[:, ::-1] if p["horizontal"] else array
            result = result[::-1] if p["vertical"] else result
            result = geometry(result.copy(), horizontal=p["horizontal"], vertical=p["vertical"])
    elif name in ("rotate", "random_rotate"):
        angle = p["angle"] if name == "rotate" else float(random.uniform(*p["angle_range"]))
        matrix = cv.getRotationMatrix2D((w/2, h/2), angle, 1)
        target = (w, h)
        if p["expand"]:
            cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
            target = (int(np.ceil(w*cos+h*sin)), int(np.ceil(h*cos+w*sin)))
            matrix[:, 2] += ((target[0]-w)/2, (target[1]-h)/2)
        inverse = cv.invertAffineTransform(matrix)
        result = geometry(cv.warpAffine(np.asarray(array), matrix, target, flags=_interpolation(p.get("interpolation", "bilinear")), borderValue=_fill_for_color(p.get("fill", 0), color)), inverse_matrix=inverse.tolist(), angle=angle, expand=p["expand"])
    elif name in ("affine", "perspective"):
        # Public coefficients map destination coordinates to source coordinates.
        matrix = np.asarray(p["matrix"], np.float64)
        expected = 6 if name == "affine" else 8
        if matrix.size != expected or not np.isfinite(matrix).all():
            raise ValueError(f"{name} requires {expected} finite coefficients")
        target = p.get("size") or before
        fill_val = _fill_for_color(p["fill"], color)
        if name == "affine":
            result = cv.warpAffine(np.asarray(array), matrix.reshape(2, 3), target, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderValue=fill_val)
        else:
            result = cv.warpPerspective(np.asarray(array), np.append(matrix, 1).reshape(3, 3), target, flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP, borderValue=fill_val)
        result = geometry(result, matrix=p["matrix"])
    elif name == "tile":
        tw, th = p["size"]
        overlap = p["overlap"]
        if not 0 <= overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        return [_tag(array[y:min(y+th, h), x:min(x+tw, w)].copy(), color) for y in range(0, h, max(1, int(th*(1-overlap)))) for x in range(0, w, max(1, int(tw*(1-overlap))))]
    elif name == "convert_color":
        target = {"L": "GRAY"}.get(p["target"], p["target"])
        source = color if p["source"] == "AUTO" else {"L": "GRAY"}.get(p["source"], p["source"])
        return _convert(array, target, source)
    elif name == "grayscale":
        if p["channels"] not in (1, 3):
            raise ValueError("grayscale channels must be 1 or 3")
        gray = _convert(array, "GRAY")
        return gray if p["channels"] == 1 else _convert(gray, "RGB")
    elif name == "remove_alpha":
        if color not in ("RGBA", "BGRA"):
            return _convert(array, "RGB")
        rgba = _convert(array, "RGBA")
        alpha = rgba[..., 3:4].astype(np.float32)/(255 if array.dtype == np.uint8 else 1)
        result = _finish(rgba[..., :3]*alpha+np.asarray(p["background"][:3])*(1-alpha), array)
        color = "RGB"
    elif name in ("brightness", "contrast", "saturation", "temperature", "tint", "white_balance", "gamma", "invert", "solarize", "posterize", "autocontrast", "equalize", "clahe", "hue"):
        rgb = _convert(array, "RGB") if color not in ("RGB", "GRAY") else array
        pixels = np.asarray(rgb).astype(np.float32)
        alpha = array[..., 3:4] if color in ("RGBA", "BGRA") else None
        if name == "brightness":
            result = pixels*p["factor"]
        elif name == "contrast":
            gray = _convert(rgb, "GRAY")
            mean = float(gray.mean())
            result = mean + (pixels-mean)*p["factor"]
        elif name == "saturation":
            gray = _convert(rgb, "GRAY")[..., None] if pixels.ndim == 3 else pixels
            result = gray+(pixels-gray)*p["factor"]
        elif name == "hue":
            hsv = _convert(rgb, "HSV").copy()
            period = 180 if hsv.dtype == np.uint8 else 360
            hsv[..., 0] = (hsv[..., 0].astype(np.float32)+p["value"]*period) % period
            result = _convert(hsv, "RGB")
        elif name in ("temperature", "tint", "white_balance"):
            if pixels.ndim != 3 or pixels.shape[-1] != 3:
                raise ValueError(f"{name} requires three color channels")
            if name == "white_balance":
                if p["method"] != "gray_world":
                    raise ValueError("white_balance method must be gray_world")
                means = pixels.mean(axis=(0, 1))
                result = pixels*(means.mean()/np.maximum(means, 1e-6))
            else:
                gains = [1+p["value"], 1, 1-p["value"]] if name == "temperature" else [1, 1+p["value"], 1]
                result = pixels*np.asarray(gains)
        elif name == "gamma":
            if p["value"] <= 0:
                raise ValueError("gamma must be positive")
            if array.dtype != np.uint8:
                raise TypeError("gamma requires uint8 pixels with a defined [0, 255] range")
            result = np.power(pixels/255, p["value"])*255
        elif name == "autocontrast":
            _uint8(rgb, name)
            cutoff = p["cutoff"]
            low, high = cutoff if isinstance(cutoff, (list, tuple)) else (cutoff, cutoff)
            if min(low, high) < 0 or low+high >= 100:
                raise ValueError("autocontrast cutoff must retain a nonempty percentile range")
            lo = np.percentile(pixels, low, axis=(0, 1), keepdims=True)
            hi = np.percentile(pixels, 100-high, axis=(0, 1), keepdims=True)
            result = np.where(hi > lo, (pixels-lo)*255/np.maximum(hi-lo, 1), pixels)
        elif name in ("equalize", "clahe"):
            _uint8(rgb, name)
            process = cv.equalizeHist if name == "equalize" else cv.createCLAHE(p["clip_limit"], p["grid_size"]).apply
            if rgb.ndim == 2:
                result = process(np.asarray(rgb))
            elif name == "equalize":
                result = np.stack([process(np.asarray(rgb[..., i])) for i in range(3)], axis=-1)
            else:
                lab = cv.cvtColor(np.asarray(rgb), cv.COLOR_RGB2LAB)
                lab[..., 0] = process(lab[..., 0])
                result = cv.cvtColor(lab, cv.COLOR_LAB2RGB)
        else:
            _uint8(rgb, name)
            if name == "invert":
                result = 255-pixels
            elif name == "solarize":
                result = np.where(pixels >= p["threshold"], 255-pixels, pixels)
            else:
                if not 1 <= p["bits"] <= 8:
                    raise ValueError("posterize bits must be in [1, 8]")
                result = np.bitwise_and(np.asarray(rgb), (255 << (8-p["bits"])) & 255)
        result = _finish(result, rgb)
        if alpha is not None:
            result = np.concatenate((result, alpha), axis=-1)
            result = _convert(_tag(result, "RGBA"), color)
        elif color not in ("RGB", "GRAY"):
            result = _convert(_tag(result, "RGB"), color)
    elif name in ("box_blur", "gaussian_blur", "median_blur", "bilateral_filter", "sharpen", "unsharp_mask", "denoise", "convolve"):
        if name == "box_blur":
            radius = p["radius"]
            if radius < 0:
                raise ValueError("blur radius must be nonnegative")
            result = ndimage.uniform_filter(np.asarray(array), size=(2*round(radius)+1, 2*round(radius)+1) + ((1,) if array.ndim == 3 else ()))
        elif name == "gaussian_blur":
            kernel = p["kernel"] | 1
            result = cv.GaussianBlur(np.asarray(array), (kernel, kernel), p["sigma"])
        elif name == "median_blur":
            result = cv.medianBlur(np.asarray(array), max(3, p["kernel"] | 1))
        elif name == "bilateral_filter":
            result = cv.bilateralFilter(np.asarray(array), p["diameter"], p["sigma_color"], p["sigma_space"])
        elif name in ("sharpen", "unsharp_mask"):
            pixels = array.astype(np.float32)
            blurred = cv.GaussianBlur(np.asarray(pixels), (0, 0), max(p.get("radius", 1), 1e-6))
            delta = pixels-blurred
            result = _finish(pixels+np.where(np.abs(delta) >= p.get("threshold", 0), delta*p["amount"], 0), array)
        elif name == "denoise":
            _uint8(array, name)
            if array.ndim == 2:
                result = cv.fastNlMeansDenoising(np.asarray(array), h=p["strength"])
            else:
                bgr = _convert(array, "BGR")
                result = _convert(_tag(cv.fastNlMeansDenoisingColored(np.asarray(bgr), None, p["strength"], p["strength"], 7, 21), "BGR"), color)
        else:
            if p["scale"] == 0:
                raise ValueError("convolve scale must be nonzero")
            result = cv.filter2D(np.asarray(array), cv.CV_32F, p["kernel"])
            result = _finish(result/(p["scale"] if p["scale"] is not None else 1)+p["offset"], array)
    elif name in ("threshold", "adaptive_threshold", "otsu_threshold", "triangle_threshold", "canny", "sobel", "scharr", "laplacian"):
        gray = np.asarray(_convert(array, "GRAY"))
        if name not in ("threshold", "sobel", "scharr", "laplacian"):
            _uint8(gray, name)
        modes = {"binary": cv.THRESH_BINARY, "binary_inv": cv.THRESH_BINARY_INV, "truncate": cv.THRESH_TRUNC, "to_zero": cv.THRESH_TOZERO, "to_zero_inv": cv.THRESH_TOZERO_INV}
        if name == "threshold":
            _, result = cv.threshold(gray, p["value"], p["max_value"], modes[p["mode"]])
        elif name == "adaptive_threshold":
            method = cv.ADAPTIVE_THRESH_GAUSSIAN_C if p["method"] == "gaussian" else cv.ADAPTIVE_THRESH_MEAN_C
            result = cv.adaptiveThreshold(gray, 255, method, modes[p["mode"]], max(3, p["block_size"] | 1), p["constant"])
        elif name in ("otsu_threshold", "triangle_threshold"):
            _, result = cv.threshold(gray, 0, 255, modes[p["mode"]] | (cv.THRESH_OTSU if name == "otsu_threshold" else cv.THRESH_TRIANGLE))
        elif name == "canny":
            result = cv.Canny(gray, p["low"], p["high"], apertureSize=p["aperture_size"])
        elif name == "laplacian":
            result = cv.convertScaleAbs(cv.Laplacian(gray, cv.CV_32F, ksize=p["kernel"]))
        else:
            result = cv.convertScaleAbs(cv.Sobel(gray, cv.CV_32F, p["dx"], p["dy"], ksize=p["kernel"]) if name == "sobel" else cv.Scharr(gray, cv.CV_32F, p["dx"], p["dy"]))
        color = "GRAY"
    elif name == "morphology":
        codes = {"erode": cv.MORPH_ERODE, "dilate": cv.MORPH_DILATE, "open": cv.MORPH_OPEN, "close": cv.MORPH_CLOSE, "gradient": cv.MORPH_GRADIENT, "tophat": cv.MORPH_TOPHAT, "blackhat": cv.MORPH_BLACKHAT}
        result = cv.morphologyEx(np.asarray(array), codes[p["operation"]], _kernel(p["kernel"]), iterations=p["iterations"])
    elif name in ("cast", "rescale", "normalize", "clamp"):
        if name == "cast":
            result = array.astype(p["dtype"])
        elif name == "rescale":
            result = array.astype(np.float32)*p["scale"]
        elif name == "clamp":
            result = np.clip(array, p["min_value"], p["max_value"])
        else:
            result = array.astype(np.float32)
            if p["scale"] is not None:
                if p["scale"] == 0:
                    raise ValueError("normalize scale must be nonzero")
                result = result/p["scale"]
            if p["mean"] is not None:
                result = result-np.asarray(p["mean"], np.float32)
            if p["std"] is not None:
                if np.any(np.asarray(p["std"]) == 0):
                    raise ValueError("normalize std must be nonzero")
                result = result/np.asarray(p["std"], np.float32)
    elif name in ("apply_mask", "composite", "blend", "alpha_composite", "add", "subtract", "difference", "multiply"):
        first = array
        if name == "composite":
            first, second = _resolve_other(p["foreground"]), _resolve_other(p["background"])
            color = _color(first)
        elif name == "apply_mask":
            second = np.zeros_like(first)
        else:
            second = _resolve_other(p["other"])
        if second.shape[:2] != first.shape[:2]:
            second = cv.resize(second, (first.shape[1], first.shape[0]))
        if name in ("apply_mask", "composite"):
            mask = _resolve_other(p["mask"])
            if mask.ndim == 3:
                mask = _convert(mask, "GRAY")
            mask = cv.resize(np.asarray(mask), (first.shape[1], first.shape[0])).astype(np.float32)/(255 if mask.dtype == np.uint8 else 1)
            if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
                raise ValueError("Soft masks must be finite and in [0, 1], or uint8 in [0, 255]")
            if first.ndim == 3:
                mask = mask[..., None]
            result = first.astype(np.float32)*mask+second.astype(np.float32)*(1-mask)
        elif name == "alpha_composite":
            first = _convert(first, "RGBA").astype(np.float32)
            second = _convert(second, "RGBA").astype(np.float32)
            maximum = 255 if array.dtype == np.uint8 else 1
            a, b = first[..., 3:4]/maximum, second[..., 3:4]/maximum
            alpha = b+a*(1-b)
            rgb = np.divide(second[..., :3]*b+first[..., :3]*a*(1-b), alpha, out=np.zeros_like(first[..., :3]), where=alpha > 0)
            result = np.concatenate((rgb, alpha*maximum), axis=-1)
            color = "RGBA"
        else:
            second = _convert(second, _color(first))
            a, b = first.astype(np.float32), second.astype(np.float32)
            if name == "blend":
                result = a*(1-p["alpha"])+b*p["alpha"]
            elif name == "add":
                result = (a+b)*p["scale"]
            elif name == "subtract":
                result = a-b
            elif name == "difference":
                result = np.abs(a-b)
            else:
                result = a*b/(255 if array.dtype == np.uint8 else 1)
        result = _finish(result, array)
    elif name in ("random_apply", "random_choice"):
        selected = p["operation"] if name == "random_apply" and random.random() < p["probability"] else None
        if name == "random_choice":
            selected = p["operations"][int(random.integers(len(p["operations"])))]
        result = value
        for step in (selected.operations if isinstance(selected, Compose) else (() if selected is None else (selected,))):
            result = execute_operation(result, step, trace, rng=random)
        return result
    elif name == "color_jitter":
        from . import transforms as t
        result = value
        for key in ("brightness", "contrast", "saturation", "hue"):
            amount = p[key]
            if amount:
                factor = float(random.uniform(-amount, amount)) if key == "hue" else float(random.uniform(max(0, 1-amount), 1+amount))
                result = execute_builtin(result, getattr(t, key)(factor), trace, rng=random)
        return result
    elif name == "random_erasing":
        result = array.copy()
        if random.random() < p["probability"]:
            side = max(1, int((h*w*random.uniform(*p["scale"]))**0.5))
            eh, ew = min(h, side), min(w, side)
            top, left = int(random.integers(h-eh+1)), int(random.integers(w-ew+1))
            result[top:top+eh, left:left+ew] = _fill_for_color(p["value"], color)
    else:
        raise ValueError(f"Unknown preprocessing operation: {name}")
    return _tag(result, color)

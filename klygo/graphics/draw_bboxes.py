"""Two-pass non-destructive bounding box rendering using OpenCV and Pillow."""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple, Union
import zlib

import numpy as np
import PIL.Image
import PIL.ImageDraw
import PIL.ImageFont

__all__ = ["COLOR_PALETTE", "draw"]

# Independent 20-color canonical RGB palette for deterministic class styling
COLOR_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (235, 64, 52),    # Crimson Red
    (34, 139, 230),   # Cobalt Blue
    (46, 204, 113),   # Emerald Green
    (243, 156, 18),   # Amber Gold
    (155, 89, 182),   # Amethyst Purple
    (26, 188, 156),   # Teal Mint
    (231, 76, 140),   # Magenta Rose
    (52, 73, 94),     # Slate Navy
    (230, 126, 34),   # Tangerine
    (22, 160, 133),   # Deep Seafoam
    (41, 128, 185),   # Cerulean
    (192, 57, 43),    # Brick Red
    (142, 68, 173),   # Royal Violet
    (39, 174, 96),    # Forest Jade
    (211, 84, 0),     # Burnt Orange
    (0, 172, 193),    # Cyan Horizon
    (124, 179, 66),   # Olive Lime
    (244, 81, 30),    # Vermilion
    (94, 53, 177),    # Indigo
    (216, 27, 96),    # Berry Pink
)

_DEFAULT_FONT_CANDIDATES: Tuple[str, ...] = (
    "DejaVuSans.ttf",
    "Arial.ttf",
    "arial.ttf",
    "LiberationSans-Regular.ttf",
    "calibri.ttf",
    "SegoeUI.ttf",
)


def _import_cv2():
    """Lazily import OpenCV when available."""
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def _normalize_rgb_tuple(color: Sequence[int]) -> Tuple[int, int, int]:
    if len(color) != 3:
        raise ValueError(f"Expected 3-element RGB tuple, got {color!r}.")
    return (int(color[0]), int(color[1]), int(color[2]))


def _normalize_image(
    image: Any,
) -> Tuple[np.ndarray, bool, Optional[np.ndarray], str]:
    """Normalize input image into a writable RGB uint8 array without mutating the source."""
    if (
        hasattr(image, "__len__")
        and not isinstance(image, (np.ndarray, PIL.Image.Image, str, bytes))
        and hasattr(image, "__getitem__")
    ):
        if len(image) > 0:
            image = image[0]

    if isinstance(image, np.ndarray):
        output_kind = "ndarray"
        if image.ndim == 2:
            base_rgb = np.stack([image] * 3, axis=-1)
            alpha_channel = None
        elif image.ndim == 3 and image.shape[2] == 1:
            base_rgb = np.repeat(image, 3, axis=-1)
            alpha_channel = None
        elif image.ndim == 3 and image.shape[2] == 4:
            alpha_channel = image[:, :, 3:4].copy()
            base_rgb = image[:, :, :3]
        elif image.ndim == 3 and image.shape[2] == 3:
            alpha_channel = None
            base_rgb = image
        else:
            raise ValueError(f"Unsupported NumPy image shape: {image.shape}.")

        if base_rgb.dtype != np.uint8:
            base_rgb = np.clip(base_rgb, 0, 255).astype(np.uint8)
        canvas_rgb = np.ascontiguousarray(base_rgb.copy())
        return canvas_rgb, True, alpha_channel, output_kind

    if hasattr(image, "to_pil"):
        pil_img = image.to_pil(cache=False).copy()
    elif isinstance(image, PIL.Image.Image):
        pil_img = image.copy()
    else:
        raise TypeError(
            f"Unsupported image type: {type(image)}. Expected PIL.Image.Image, numpy.ndarray, or LazyImage."
        )

    alpha_channel = None
    if pil_img.mode == "RGBA":
        rgba = np.asarray(pil_img)
        alpha_channel = rgba[:, :, 3:4].copy()
        canvas_rgb = np.ascontiguousarray(rgba[:, :, :3].copy())
    elif pil_img.mode == "LA":
        rgba = np.asarray(pil_img.convert("RGBA"))
        alpha_channel = rgba[:, :, 3:4].copy()
        canvas_rgb = np.ascontiguousarray(rgba[:, :, :3].copy())
    else:
        rgb_img = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
        canvas_rgb = np.ascontiguousarray(np.asarray(rgb_img, dtype=np.uint8).copy())

    return canvas_rgb, False, alpha_channel, "pil"


def _restore_output(
    canvas_rgb: np.ndarray,
    is_np: bool,
    alpha_channel: Optional[np.ndarray],
) -> Union[PIL.Image.Image, np.ndarray]:
    """Restore the annotated RGB canvas back into the caller's image representation."""
    if alpha_channel is not None:
        out_rgba = np.concatenate([canvas_rgb, alpha_channel], axis=-1)
        return out_rgba if is_np else PIL.Image.fromarray(out_rgba, mode="RGBA")
    return canvas_rgb if is_np else PIL.Image.fromarray(canvas_rgb, mode="RGB")


def _unpack_detections(
    bboxes: Any,
    labels: Optional[Sequence[Any]],
    scores: Optional[Sequence[Any]],
) -> Tuple[List[Tuple[float, float, float, float]], Optional[List[Any]], Optional[List[Any]], Optional[List[Any]]]:
    """Unpack boxes and optional metadata from sequences or Detection containers."""
    class_ids = None
    if hasattr(type(bboxes), "xyxy") or hasattr(bboxes, "boxes"):
        if labels is None and hasattr(bboxes, "labels"):
            labels = list(bboxes.labels)
        if scores is None and hasattr(bboxes, "scores"):
            scores = list(bboxes.scores)
        if hasattr(bboxes, "class_ids"):
            class_ids = list(bboxes.class_ids)
        bboxes = bboxes.xyxy if hasattr(type(bboxes), "xyxy") else bboxes.boxes

    norm_boxes: List[Tuple[float, float, float, float]] = []
    for b in bboxes:
        if hasattr(b, "xmin"):
            coords = (float(b.xmin), float(b.ymin), float(b.xmax), float(b.ymax))
        elif hasattr(b, "box"):
            x1, y1, x2, y2 = b.box
            coords = (float(x1), float(y1), float(x2), float(y2))
        else:
            x1, y1, x2, y2 = b[:4] if len(b) == 6 else b
            coords = (float(x1), float(y1), float(x2), float(y2))
        norm_boxes.append(coords)

    labels_list = list(labels) if labels is not None else None
    scores_list = list(scores) if scores is not None else None
    return norm_boxes, labels_list, scores_list, class_ids


def _resolve_box_color(
    idx: int,
    class_ids: Optional[List[Any]],
    labels: Optional[List[Any]],
    override_rgb: Optional[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    """Resolve deterministic canonical RGB color for a detection index."""
    if override_rgb is not None:
        return override_rgb
    if class_ids is not None and idx < len(class_ids) and class_ids[idx] is not None:
        return COLOR_PALETTE[int(class_ids[idx]) % len(COLOR_PALETTE)]
    if labels is not None and idx < len(labels) and labels[idx] is not None:
        lbl = str(labels[idx])
        parts = lbl.split(" ", 1)
        if len(parts) == 2 and parts[0].isdigit():
            return COLOR_PALETTE[int(parts[0]) % len(COLOR_PALETTE)]
        if lbl.isdigit():
            return COLOR_PALETTE[int(lbl) % len(COLOR_PALETTE)]
        stable_idx = zlib.crc32(lbl.encode("utf-8")) % len(COLOR_PALETTE)
        return COLOR_PALETTE[stable_idx]
    return COLOR_PALETTE[idx % len(COLOR_PALETTE)]


def _resolve_text_color(
    bg_rgb: Tuple[int, int, int],
    override_rgb: Optional[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    """Select high-contrast black or white text unless explicitly overridden."""
    if override_rgb is not None:
        return override_rgb
    r, g, b = bg_rgb
    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    return (0, 0, 0) if luminance > 160.0 else (255, 255, 255)


def _format_caption(
    idx: int,
    labels: Optional[List[Any]],
    scores: Optional[List[Any]],
    show_labels: bool,
    show_scores: bool,
) -> str:
    """Format label and confidence score to two decimal places."""
    parts: List[str] = []
    if show_labels and labels is not None and idx < len(labels) and labels[idx] is not None:
        lbl = str(labels[idx])
        if lbl:
            parts.append(lbl)
    if show_scores and scores is not None and idx < len(scores) and scores[idx] is not None:
        parts.append(f"{float(scores[idx]):.2f}")
    return " ".join(parts)


def _find_badge_position(
    box: Tuple[float, float, float, float],
    bw: int,
    bh: int,
    w_img: int,
    h_img: int,
    occupied: List[List[int]],
) -> Tuple[int, int]:
    """Find optimal non-overlapping position for a caption badge near its box."""
    xmin, ymin, xmax, ymax = box
    ixmin = int(round(xmin))
    iymin = int(round(ymin))
    ixmax = int(round(xmax))
    iymax = int(round(ymax))

    box_w = max(0, ixmax - ixmin)
    box_h = max(0, iymax - iymin)
    is_small_box = box_w < bw or box_h < bh * 2

    max_x = max(0, w_img - bw)
    max_y = max(0, h_img - bh)
    bx_base = max(0, min(ixmin, max_x))
    candidates: List[Tuple[int, int]] = []

    # 1. Outside top-left (preferred)
    if iymin - bh >= 0:
        candidates.append((bx_base, iymin - bh))

    # For small boxes, prefer outside positions before placing the badge inside the box
    if is_small_box:
        if iymax + bh <= h_img:
            candidates.append((bx_base, max(0, iymax)))
        if ixmin - bw >= 0:
            candidates.append((ixmin - bw, max(0, min(iymin, max_y))))
        if ixmax + bw <= w_img:
            candidates.append((ixmax, max(0, min(iymin, max_y))))
    elif iymin + bh <= h_img:
        # 2. Inside top-left for larger boxes
        candidates.append((bx_base, max(0, iymin)))

    # 3. Stacked above/below or shifted horizontally next to occupied badges
    for occ in occupied:
        ox1, oy1, ox2, oy2 = occ
        if oy2 + bh <= h_img:
            candidates.append((bx_base, oy2))
        if oy1 - bh >= 0:
            candidates.append((bx_base, oy1 - bh))
        if ox2 + bw <= w_img:
            if iymin - bh >= 0:
                candidates.append((ox2, iymin - bh))
            if iymin + bh <= h_img:
                candidates.append((ox2, max(0, iymin)))
        if ox1 - bw >= 0:
            if iymin - bh >= 0:
                candidates.append((ox1 - bw, iymin - bh))
            if iymin + bh <= h_img:
                candidates.append((ox1 - bw, max(0, iymin)))

    # 4. Remaining inside/outside fallbacks
    if is_small_box and iymin + bh <= h_img:
        candidates.append((bx_base, max(0, iymin)))
    if iymax - bh >= 0 and iymax - bh >= iymin:
        candidates.append((bx_base, iymax - bh))
    if not is_small_box and iymax + bh <= h_img:
        candidates.append((bx_base, max(0, iymax)))

    best_candidate: Optional[Tuple[int, int]] = None
    min_overlap = float("inf")

    for cx, cy in candidates:
        cx = max(0, min(cx, max_x))
        cy = max(0, min(cy, max_y))
        cand_rect = [cx, cy, cx + bw, cy + bh]

        total_overlap = 0
        for occ in occupied:
            dx = max(0, min(cand_rect[2], occ[2]) - max(cand_rect[0], occ[0]))
            dy = max(0, min(cand_rect[3], occ[3]) - max(cand_rect[1], occ[1]))
            if dx > 0 and dy > 0:
                total_overlap += dx * dy

        if total_overlap == 0:
            return cx, cy

        if total_overlap < min_overlap:
            min_overlap = total_overlap
            best_candidate = (cx, cy)

    if best_candidate is not None:
        return best_candidate
    fallback_y = max(0, min(iymin - bh if iymin - bh >= 0 else iymin, max_y))
    return (bx_base, fallback_y)


def _load_pillow_font(font_size: int, font_path: Optional[str] = None) -> PIL.ImageFont.ImageFont:
    """Resolve a TrueType font independently of model libraries, with default fallback."""
    candidates = [font_path, *_DEFAULT_FONT_CANDIDATES] if font_path else list(_DEFAULT_FONT_CANDIDATES)
    for name in candidates:
        if not name:
            continue
        try:
            return PIL.ImageFont.truetype(name, font_size)
        except Exception:
            continue
    return PIL.ImageFont.load_default()


def _needs_pillow(
    captions: Sequence[str],
    font_path: Optional[str],
    requested_backend: Optional[str],
    cv2_mod: Any,
) -> bool:
    if requested_backend is not None:
        norm = str(requested_backend).strip().lower()
        if norm in {"pil", "pillow"}:
            return True
        if norm in {"cv2", "opencv"}:
            if cv2_mod is None:
                raise ImportError("OpenCV (cv2) is required when backend='opencv'.")
            return False
        raise ValueError(f"Unsupported rendering backend: {requested_backend!r}.")

    if cv2_mod is None or font_path is not None:
        return True
    return any(ord(ch) > 127 for cap in captions for ch in cap)


def _render_opencv(
    cv2: Any,
    canvas_rgb: np.ndarray,
    boxes: List[Tuple[float, float, float, float]],
    box_colors: List[Tuple[int, int, int]],
    captions: List[str],
    line_width: int,
    font_size: int,
    text_override: Optional[Tuple[int, int, int]],
) -> np.ndarray:
    """Two-pass OpenCV renderer operating directly on canonical RGB arrays."""
    h_img, w_img = canvas_rgb.shape[:2]

    # Pass 1: Draw all bounding box outlines
    for idx, (xmin, ymin, xmax, ymax) in enumerate(boxes):
        pt1 = (int(round(xmin)), int(round(ymin)))
        pt2 = (int(round(xmax)), int(round(ymax)))
        cv2.rectangle(canvas_rgb, pt1, pt2, box_colors[idx], thickness=line_width, lineType=cv2.LINE_AA)

    # Pass 2: Draw all label backgrounds and anti-aliased text
    font_face = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(font_size / 28.0, 0.38)
    font_thickness = max(1, round(line_width * 0.6))
    pad_x = max(4, round(font_size * 0.25))
    pad_y = max(3, round(font_size * 0.2))
    occupied_badges: List[List[int]] = []

    for idx, box in enumerate(boxes):
        caption = captions[idx]
        if not caption:
            continue

        bg_rgb = box_colors[idx]
        txt_rgb = _resolve_text_color(bg_rgb, text_override)
        (tw, th), baseline = cv2.getTextSize(caption, font_face, font_scale, font_thickness)
        bw = tw + 2 * pad_x
        bh = th + baseline + 2 * pad_y

        bx, by = _find_badge_position(box, bw, bh, w_img, h_img, occupied_badges)
        occupied_badges.append([bx, by, bx + bw, by + bh])

        cv2.rectangle(
            canvas_rgb,
            (bx, by),
            (bx + bw, by + bh),
            bg_rgb,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        text_org = (bx + pad_x, by + pad_y + th)
        cv2.putText(
            canvas_rgb,
            caption,
            text_org,
            font_face,
            font_scale,
            txt_rgb,
            thickness=font_thickness,
            lineType=cv2.LINE_AA,
        )

    return canvas_rgb


def _render_pillow(
    canvas_rgb: np.ndarray,
    boxes: List[Tuple[float, float, float, float]],
    box_colors: List[Tuple[int, int, int]],
    captions: List[str],
    line_width: int,
    font_size: int,
    text_override: Optional[Tuple[int, int, int]],
    font_path: Optional[str],
) -> np.ndarray:
    """Two-pass Pillow renderer supporting Unicode labels and custom TrueType fonts."""
    h_img, w_img = canvas_rgb.shape[:2]
    pil_img = PIL.Image.fromarray(canvas_rgb, mode="RGB")
    drawer = PIL.ImageDraw.Draw(pil_img)
    font = _load_pillow_font(font_size, font_path=font_path)

    # Pass 1: Draw all bounding box outlines
    for idx, (xmin, ymin, xmax, ymax) in enumerate(boxes):
        drawer.rectangle([xmin, ymin, xmax, ymax], outline=box_colors[idx], width=line_width)

    # Pass 2: Draw all label backgrounds and text
    pad_x = max(4, round(font_size * 0.25))
    pad_y = max(3, round(font_size * 0.18))
    occupied_badges: List[List[int]] = []

    for idx, box in enumerate(boxes):
        caption = captions[idx]
        if not caption:
            continue

        bg_rgb = box_colors[idx]
        txt_rgb = _resolve_text_color(bg_rgb, text_override)
        tb = font.getbbox(caption)
        tw = tb[2] - tb[0]
        th = tb[3] - tb[1]
        bw = tw + 2 * pad_x
        bh = th + 2 * pad_y

        bx, by = _find_badge_position(box, bw, bh, w_img, h_img, occupied_badges)
        badge_rect = [bx, by, bx + bw, by + bh]
        occupied_badges.append(badge_rect)

        drawer.rectangle(badge_rect, fill=bg_rgb)
        drawer.text((bx + pad_x - tb[0], by + pad_y - tb[1]), caption, fill=txt_rgb, font=font)

    return np.asarray(pil_img, dtype=np.uint8)


def draw(
    image: Union[PIL.Image.Image, np.ndarray],
    bboxes: Any,
    labels: Optional[List[str]] = None,
    scores: Optional[List[float]] = None,
    thickness: Optional[int] = None,
    line_width: Optional[int] = None,
    font_size: Optional[int] = None,
    box_color: Optional[Tuple[int, int, int]] = None,
    text_color: Optional[Tuple[int, int, int]] = None,
    show_labels: bool = True,
    show_scores: bool = True,
    color: str = "rgb",
    **kwargs,
) -> Union[PIL.Image.Image, np.ndarray]:
    """Draw bounding boxes and optional caption badges on a copy of an image.

    Uses two-pass rendering (all box outlines first, then anti-collision label badges)
    with OpenCV as the default backend for ASCII labels and Pillow for Unicode labels,
    custom TrueType fonts, or when OpenCV is unavailable.

    Parameters
    ----------
    image : PIL.Image.Image or numpy.ndarray
        Source image. NumPy channel order is specified by color.
    color : str, default="rgb"
        Source channel order: rgb, bgr, rgba or bgra. Output preserves it.
    bboxes : list or Detection
        Boxes in ``[xmin, ymin, xmax, ymax]`` pixel coordinates or a Klygo Detection frame.
    labels : list of str, optional
        Class labels, matched to boxes by index.
    scores : list of float, optional
        Confidence values, matched to boxes by index.
    thickness, line_width : int, optional
        Border width in pixels. ``line_width`` takes precedence.
    font_size : int, optional
        Caption font size in pixels.
    box_color, text_color : tuple of int, optional
        RGB overrides for the box border and caption text. When ``text_color`` is omitted,
        high-contrast black or white text is selected automatically per badge color.
    show_labels, show_scores : bool
        Whether to include labels and scores in captions.
    **kwargs : Any
        Supports legacy ``width`` fallback border width, ``font_path``, and ``backend``.

    Returns
    -------
    PIL.Image.Image or numpy.ndarray
        Annotated copy in the same representation as ``image``.
    """
    norm_boxes, norm_labels, norm_scores, class_ids = _unpack_detections(bboxes, labels, scores)
    if class_ids is None and kwargs.get("class_ids") is not None:
        class_ids = list(kwargs["class_ids"])
    from klygo.media._pixels import _convert, _color
    source_color = color.upper()
    if source_color not in {"RGB", "BGR", "RGBA", "BGRA"}:
        raise ValueError("color must be rgb, bgr, rgba or bgra")
    if isinstance(image, np.ndarray):
        source_color = getattr(image, "_color_space", None) or source_color
        if image.ndim == 3 and image.shape[-1] == 4 and source_color in ("RGB", "BGR"):
            source_color += "A"
        image = _convert(image, "RGBA" if image.ndim == 3 and image.shape[-1] == 4 else "RGB", source_color)
    canvas_rgb, is_np, alpha_channel, _ = _normalize_image(image)
    if not norm_boxes:
        result = _restore_output(canvas_rgb, is_np, alpha_channel)
        if not is_np:
            return result
        rendered_color = "RGBA" if result.ndim == 3 and result.shape[-1] == 4 else "RGB"
        return _convert(result, source_color, rendered_color)

    h_img, w_img = canvas_rgb.shape[:2]
    actual_lw = int(line_width or thickness or kwargs.get("width") or max(round(min(w_img, h_img) * 0.0035), 2))
    actual_fs = int(font_size or max(round(min(w_img, h_img) * 0.03), 13))

    box_override = _normalize_rgb_tuple(box_color) if box_color is not None else None
    text_override = _normalize_rgb_tuple(text_color) if text_color is not None else None

    box_colors = [
        _resolve_box_color(idx, class_ids, norm_labels, box_override)
        for idx in range(len(norm_boxes))
    ]
    captions = [
        _format_caption(idx, norm_labels, norm_scores, show_labels, show_scores)
        for idx in range(len(norm_boxes))
    ]

    font_path = kwargs.get("font_path")
    requested_backend = kwargs.get("backend")
    cv2_mod = _import_cv2()

    if _needs_pillow(captions, font_path, requested_backend, cv2_mod):
        rendered_rgb = _render_pillow(
            canvas_rgb,
            norm_boxes,
            box_colors,
            captions,
            actual_lw,
            actual_fs,
            text_override,
            font_path=font_path,
        )
    else:
        rendered_rgb = _render_opencv(
            cv2_mod,
            canvas_rgb,
            norm_boxes,
            box_colors,
            captions,
            actual_lw,
            actual_fs,
            text_override,
        )

    result = _restore_output(rendered_rgb, is_np, alpha_channel)
    if not is_np:
        return result
    rendered_color = "RGBA" if result.ndim == 3 and result.shape[-1] == 4 else "RGB"
    return _convert(result, source_color, rendered_color)

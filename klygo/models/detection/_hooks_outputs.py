"""Input, prompt, and output hooks for object detection models."""

from __future__ import annotations

import math
import re
from contextvars import ContextVar
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Optional

import numpy as np
from PIL import Image

from klygo import validators

from .functional import (
    _normalize_names,
    convert_boxes,
    dequantize_boxes,
    resolve_labels,
    scale_boxes,
    source_size,
    to_numpy,
    validate_boxes,
)
from ._results_box import _names
from .results import Detection, build_detections

_EMPTY_BOXES = np.empty((0, 4), dtype=np.float64)


_EMPTY_SCORES = np.empty((0,), dtype=np.float64)


_EMPTY_CIDS = np.empty((0,), dtype=np.int32)


def _empty_record(*, scoreless: bool = False) -> dict[str, Any]:
    return {
        "boxes": _EMPTY_BOXES,
        "scores": None if scoreless else _EMPTY_SCORES,
        "labels": [],
        "class_ids": _EMPTY_CIDS,
    }


def _normalize_output_images(images: Any) -> Any:
    """Ensure single PIL images or 3D/4D arrays become a sequence for output hooks."""
    if isinstance(images, np.ndarray) and images.ndim == 4:
        return list(images)
    if isinstance(images, (Image.Image, np.ndarray)):
        return [images]
    return images


class BaseOutputHook:
    """Convert native output to detection records and build frames without filtering.

    Native mode preserves the original object. Thresholding, class selection,
    NMS, clipping and output limiting belong to native postprocessors or explicit
    operations on the returned detections.
    """

    _backend_owned_output = False

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
        names: Optional[Mapping[int, Any] | Sequence[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        images = _normalize_output_images(images)
        records = self.format(predictions, names=names, **kwargs)
        return build_detections(images, records, metadata=metadata, names=names)

    @staticmethod
    def image_sizes(images: Any) -> list[tuple[int, int]]:
        """Return ``(width, height)`` sizes for normalized image inputs."""
        return [source_size(image) for image in _normalize_output_images(images)]

    @staticmethod
    def target_sizes(images: Any) -> list[tuple[int, int]]:
        """Return ``(height, width)`` target sizes for Hugging Face postprocessors."""
        return [source_size(image)[::-1] for image in _normalize_output_images(images)]

    # Subclasses may extend these declarations for their SDK's payload.
    native_shared_keys = frozenset()
    native_batch_keys = frozenset({
        "boxes", "scores", "labels", "classes", "class_ids", "confidence",
        "num_detections", "logits", "pred_boxes", "last_hidden_state",
        "detection_boxes", "detection_scores", "detection_classes",
        "raw_detection_boxes", "raw_detection_scores",
        "box_predictions", "class_predictions", "bboxes",
        "output_boxes", "output_scores", "masks", "pred_masks",
        "embeddings", "sequences", "sequences_scores", "beam_indices",
        "encoder_last_hidden_state", "intermediate_hidden_states",
        "intermediate_reference_points", "init_reference_points",
        "encoder_last_hidden_state_vision", "encoder_last_hidden_state_text",
        "enc_outputs_class", "enc_outputs_coord_logits", "enc_outputs_coord",
        "enc_topk_bboxes", "enc_topk_logits", "pred_corners", "ref_points",
        "initial_reference_points", "intermediate_logits", "intermediate_bboxes",
        "intermediate_corners", "intermediate_scores",
        "intermediate_predicted_corners", "intermediate_predicted_bboxes",
        "intermediate_predicted_logits", "predicted_corners",
        "pre_bboxes", "pre_logits",
        "input_ids", "attention_mask", "token_type_ids",
        "encoder_logits", "encoder_pred_boxes", "detection_multiclass_scores",
        "detection_anchor_indices",
    })

    def split_native(self, predictions: Any, expected_count: int) -> list[Any]:
        """Split a batch native payload into exactly ``expected_count`` per-image items."""
        from ._inference import UnsupportedInference

        if expected_count <= 0:
            return []
        if isinstance(predictions, tuple):
            raise UnsupportedInference(
                f"{type(self).__name__}: ambiguous field tuple of length {len(predictions)}. "
                "Declare tuple semantics in the backend output hook."
            )
        if isinstance(predictions, list):
            if len(predictions) == expected_count:
                return list(predictions)
            raise UnsupportedInference(
                f"{type(self).__name__}: native batch sequence length {len(predictions)} "
                f"does not match expected image count {expected_count}"
            )
        if isinstance(predictions, Mapping):
            batch_keys = []
            for key, value in predictions.items():
                if value is None or key in self.native_shared_keys:
                    continue
                if key not in self.native_batch_keys:
                    if hasattr(value, "shape") or isinstance(value, (list, tuple, Mapping)):
                        raise UnsupportedInference(
                            f"{type(self).__name__}: declare {key!r} in native_batch_keys "
                            "or native_shared_keys, or implement split_native()"
                        )
                    continue
                if hasattr(value, "shape") and len(value.shape) >= 1:
                    if int(value.shape[0]) != expected_count:
                        raise UnsupportedInference(
                            f"{type(self).__name__}: field {key!r} has shape {tuple(value.shape)}, "
                            f"expected batch dimension {expected_count}"
                        )
                    batch_keys.append(key)
                elif isinstance(value, (list, tuple)):
                    if len(value) != expected_count:
                        raise UnsupportedInference(
                            f"{type(self).__name__}: field {key!r} has length {len(value)}, "
                            f"expected batch size {expected_count}"
                        )
                    batch_keys.append(key)
                else:
                    raise UnsupportedInference(
                        f"{type(self).__name__}: field {key!r} has no batch dimension"
                    )
            if batch_keys:
                items = []
                for idx in range(expected_count):
                    entry = {}
                    for key, value in predictions.items():
                        entry[key] = value[idx] if key in batch_keys else value
                    items.append(entry)
                return items
        if hasattr(predictions, "shape") and len(predictions.shape) >= 1:
            if int(predictions.shape[0]) != expected_count:
                raise UnsupportedInference(
                    f"{type(self).__name__}: expected {expected_count} rows, got {predictions.shape}"
                )
            return [predictions[i] for i in range(expected_count)]
        if expected_count == 1 and not isinstance(predictions, Mapping):
            return [predictions]
        raise UnsupportedInference(
            f"{type(self).__name__} cannot safely split native payload of type {type(predictions).__name__} "
            f"for batch size {expected_count}"
        )

    def format(self, predictions: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise NotImplementedError


class DenseDetectionOutput(BaseOutputHook):
    """Read standard dense (B, N, 4+C) normalized xyxy boxes and class scores.

    Native models own their detection heads and return this layout directly.
    Use normalized=False only for already decoded pixel-coordinate predictions.
    """

    def __init__(self, *, normalized: bool = True):
        self.normalized = normalized

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        images = list(_normalize_output_images(images))
        if self.normalized and kwargs.get("image_sizes") is None:
            kwargs["image_sizes"] = self.image_sizes(images)
        names = kwargs.pop("names", None)
        metadata = kwargs.pop("metadata", None)
        records = self.format(predictions, names=names, **kwargs)
        # Only the built-in formatter guarantees owned arrays and validated rows.
        if type(self) is DenseDetectionOutput and names is not None and len(images) == len(records):
            registry = _names(names)
            reverse = {label: cid for cid, label in registry.items()}
            if len(reverse) == len(registry) and all(
                not r["labels"] or (
                    len(registry) and len(r["labels"]) % len(registry) == 0
                    and all(registry.get(i) == label for i, label in enumerate(r["labels"][:len(registry)]))
                    and r["class_ids"].max() + 1 == len(registry)
                ) for r in records
            ):
                frames = []
                for i, (image, r) in enumerate(zip(images, records)):
                    n = len(r["labels"])
                    index = getattr(image, "frame_index", None)
                    frame = Detection._from_arrays(
                        r["boxes"], r["scores"], r["class_ids"], np.arange(n, dtype=np.int64),
                        r["labels"], frame_index=i if index is None else index, source=image,
                        metadata=metadata, registry=registry, label_ids=reverse,
                        coordinates_validated=True, next_uid=n,
                    )
                    frame._fresh_output = True
                    frames.append(frame)
                return frames
        return build_detections(images, records, metadata=metadata, names=names)

    def format(
        self,
        predictions: Any,
        *,
        image_sizes: Optional[Sequence[tuple[int, int]]] = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        dense = to_numpy(predictions, dtype=np.float64)
        if dense.ndim != 3 or dense.shape[-1] < 5:
            raise ValueError("Dense detections must have shape (batch, candidates, 4 + classes)")
        if image_sizes is not None and len(dense) != len(image_sizes):
            raise ValueError("Dense batch and image_sizes must have equal length")
        scores = dense[..., 4:]
        if not np.isfinite(dense).all() or (scores < 0).any() or (scores > 1).any():
            raise ValueError("Dense predictions require finite boxes and class scores in [0, 1]")
        _, _, channels = dense.shape
        num_classes = channels - 4
        ids = np.arange(num_classes, dtype=np.int32)
        mapping = _normalize_names(names) if names is not None and len(dense) else {}
        labels = [mapping.get(i, str(i)) for i in range(num_classes)]
        if self.normalized and image_sizes is None:
            raise ValueError("Normalized dense predictions require image_sizes")
        records = []
        for index, sample in enumerate(dense):
            boxes = sample[:, :4]
            if self.normalized:
                width, height = image_sizes[index]
                boxes = boxes * [width, height, width, height]
            # Validate each candidate once, before expanding its class scores.
            boxes, values, _, _ = validate_boxes(boxes, sample[:, 4:])
            class_ids = np.empty(len(boxes) * num_classes, dtype=np.int32)
            class_ids.reshape(-1, num_classes)[:] = ids
            records.append({
                "boxes": np.repeat(boxes, num_classes, axis=0),
                "scores": values.flatten(),
                "labels": labels * len(boxes),
                "class_ids": class_ids,
            })
        return records


class DetectionOutput(BaseOutputHook):
    """Format standard ``list[dict]`` detections (Torchvision, HF closed-set)."""

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Sequence) or isinstance(predictions, (str, bytes)):
            raise TypeError("DetectionOutput expects a sequence of per-image dicts")

        records: list[dict[str, Any]] = []
        name_map = _normalize_names(names) if names is not None and len(predictions) else {}
        for item in predictions:
            if not isinstance(item, Mapping):
                raise TypeError("Each item in DetectionOutput must be a mapping")
            boxes = to_numpy(item.get("boxes", _EMPTY_BOXES), dtype=np.float64)
            scores = to_numpy(item.get("scores", _EMPTY_SCORES), dtype=np.float64)
            raw_labels = item.get("labels", ())
            # Transfer GPU labels once per frame instead of synchronizing per box.
            if getattr(raw_labels, "ndim", None) == 1 and callable(getattr(raw_labels, "tolist", None)):
                raw_labels = raw_labels.tolist()
            else:
                raw_labels = list(raw_labels)
            if all(type(cid) is int for cid in raw_labels):
                labels = [name_map[cid] if cid in name_map else str(cid) for cid in raw_labels]
                cids_arr = np.asarray(raw_labels, dtype=np.int32)
            else:
                labels, class_ids = resolve_labels(raw_labels, names=name_map)
                cids_arr = np.array(
                    [cid if cid is not None else -1 for cid in class_ids],
                    dtype=np.int32,
                )
            boxes, scores, cids_arr, labels = validate_boxes(boxes, scores, cids_arr, labels)
            records.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels or [],
                    "class_ids": cids_arr if cids_arr is not None else _EMPTY_CIDS,
                }
            )
        return records


class SuperGradientsDetectionOutput(BaseOutputHook):
    """Convert native SuperGradients image predictions without additional filtering."""

    def split_native(self, predictions: Any, expected_count: int) -> list[Any]:
        if hasattr(predictions, "__iter__") and not isinstance(predictions, (dict, str, bytes)):
            items = list(predictions)
            if len(items) == expected_count:
                return items
        return super().split_native(predictions, expected_count)

    def format(self, predictions: Any, *, names=None, **kwargs) -> list[dict[str, Any]]:
        if predictions is None:
            return []
        frames = [predictions] if hasattr(predictions, "prediction") else predictions
        records = []
        for frame in frames:
            prediction = frame.prediction
            records.append(
                {
                    "boxes": prediction.bboxes_xyxy,
                    "scores": prediction.confidence,
                    "labels": prediction.labels,
                }
            )
        return DetectionOutput().format(records, names=names)


class SupervisionDetectionOutput(BaseOutputHook):
    """Convert supervision.Detections with native class IDs and optional class names.

    The hook does not import supervision. It accepts a single result or a batch
    of results and preserves class names embedded in the upstream result data.
    A configured background_id is a reserved non-object slot, unless names
    explicitly maps that ID to a foreground class. Native mode is unchanged.
    """

    def format(
        self, predictions: Any, *, names=None, background_id=None, **kwargs
    ) -> list[dict[str, Any]]:
        if predictions is None:
            return []
        frames = [predictions] if hasattr(predictions, "xyxy") else predictions
        records = []
        for frame in frames:
            boxes = to_numpy(frame.xyxy, dtype=np.float64).reshape(-1, 4)
            scores = (
                None if frame.confidence is None else to_numpy(frame.confidence, dtype=np.float64)
            )
            raw_ids = frame.class_id
            if raw_ids is None and len(boxes):
                raise ValueError("Detection output requires native class_id values")
            class_ids = to_numpy(raw_ids, dtype=np.int32).reshape(-1)
            native_labels = getattr(frame, "data", {}).get("class_name")
            name_map = {} if names is None else _normalize_names(names)
            labels = [
                name_map.get(
                    int(cid),
                    (str(native_labels[index]) if native_labels is not None else str(int(cid))),
                )
                for index, cid in enumerate(class_ids)
            ]
            boxes, scores, class_ids, labels = validate_boxes(boxes, scores, class_ids, labels)
            if background_id is not None and background_id not in name_map:
                foreground = class_ids != background_id
                boxes = boxes[foreground]
                scores = None if scores is None else scores[foreground]
                class_ids = class_ids[foreground]
                labels = [label for label, keep in zip(labels, foreground, strict=True) if keep]
            records.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "class_ids": class_ids,
                    "labels": labels,
                }
            )
        return records


class GroundedDetectionOutput(BaseOutputHook):
    """Format open-vocabulary / grounded ``list[dict]`` outputs (Grounding DINO, OWLv2)."""

    def format(
        self,
        predictions: Any,
        *,
        queries: Optional[Sequence[str]] = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Sequence) or isinstance(predictions, (str, bytes)):
            raise TypeError("GroundedDetectionOutput expects a sequence of per-image dicts")

        records: list[dict[str, Any]] = []
        for item in predictions:
            if not isinstance(item, Mapping):
                raise TypeError("Each item in GroundedDetectionOutput must be a mapping")
            boxes = to_numpy(item.get("boxes", _EMPTY_BOXES), dtype=np.float64)
            scores = to_numpy(item.get("scores", _EMPTY_SCORES), dtype=np.float64)
            raw_labels = item.get("text_labels")
            if raw_labels is None:
                raw_labels = item.get("labels", ())

            # Drop empty / whitespace-only labels (common in Grounding DINO)
            raw_list = list(raw_labels)
            keep_idx = [
                i
                for i, lbl in enumerate(raw_list)
                if lbl is not None and (not isinstance(lbl, str) or lbl.strip())
            ]
            if len(keep_idx) != len(raw_list):
                boxes = boxes[keep_idx] if boxes.size else _EMPTY_BOXES
                scores = scores[keep_idx] if scores.size else _EMPTY_SCORES
                raw_list = [raw_list[i] for i in keep_idx]

            labels, class_ids = resolve_labels(raw_list, names=names, queries=queries)
            cids_arr = np.array(
                [cid if cid is not None else idx for idx, cid in enumerate(class_ids)],
                dtype=np.int32,
            )
            boxes, scores, cids_arr, labels = validate_boxes(boxes, scores, cids_arr, labels)
            records.append(
                {
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels or [],
                    "class_ids": cids_arr if cids_arr is not None else _EMPTY_CIDS,
                }
            )
        return records


class ScorelessDetectionOutput(BaseOutputHook):
    """Format VLM dict outputs that carry boxes and labels without confidence scores."""

    def split_native(self, predictions, expected_count):
        if hasattr(predictions, "sequences") and not isinstance(predictions, Mapping):
            predictions = vars(predictions)
        return super().split_native(predictions, expected_count)

    def format(
        self,
        predictions: Any,
        *,
        task: Optional[str] = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        items = [predictions] if isinstance(predictions, Mapping) else list(predictions)
        records: list[dict[str, Any]] = []
        for item in items:
            if not isinstance(item, Mapping):
                raise TypeError("Each item in ScorelessDetectionOutput must be a mapping")
            payload = item.get(task, item) if task is not None and task in item else item
            raw_boxes = payload.get("bboxes", payload.get("boxes", _EMPTY_BOXES))
            raw_labels = list(payload.get("labels", ()))
            boxes = to_numpy(raw_boxes, dtype=np.float64)
            labels, class_ids = resolve_labels(raw_labels, names=names)
            cids_arr = np.array(
                [cid if cid is not None else idx for idx, cid in enumerate(class_ids)],
                dtype=np.int32,
            )
            boxes, _, cids_arr, labels = validate_boxes(boxes, None, cids_arr, labels)
            records.append(
                {
                    "boxes": boxes,
                    "scores": None,
                    "labels": labels or [],
                    "class_ids": cids_arr if cids_arr is not None else _EMPTY_CIDS,
                }
            )
        return records


_BOX_PATTERN = re.compile(r"<box>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*<(\d+)>\s*</box>")


_NONE_BOX_PATTERN = re.compile(r"<box>\s*None\s*</box>", re.IGNORECASE)


def _locate_response_text(response: Any) -> Any:
    return response[0] if isinstance(response, tuple) else response


def _locate_boxes(answer: Any, width: int, height: int) -> list[list[float]]:
    """Parse and dequantize coordinate tokens from Locate Anything output."""
    validators.validate_type(answer, str, "Locate Anything response")

    box_text = _NONE_BOX_PATTERN.sub("None", answer)
    matches = list(_BOX_PATTERN.finditer(box_text))
    if box_text.count("<box>") != len(matches) or box_text.count("</box>") != len(matches):
        raise ValueError("Malformed or truncated Locate Anything box output")
    if not matches and not re.search(r"\bnone\b", answer, re.IGNORECASE):
        raise ValueError("Locate Anything returned neither boxes nor an explicit None result")

    raw_coords = []
    for match in matches:
        x1, y1, x2, y2 = map(int, match.groups())
        if not all(0 <= value <= 1000 for value in (x1, y1, x2, y2)):
            raise ValueError("Locate Anything coordinates must be within [0, 1000]")
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Locate Anything coordinates must satisfy x1 < x2 and y1 < y2")
        raw_coords.append([x1, y1, x2, y2])

    if not raw_coords:
        return []
    return dequantize_boxes(raw_coords, (width, height), bins=1000, src_format="xyxy").tolist()


class LocateAnythingDetectionOutput(ScorelessDetectionOutput):
    """Preserve native responses or build scoreless detections from box tokens."""

    def format(self, predictions, *, image_sizes, names, **kwargs):
        records = []
        for (width, height), responses in zip(image_sizes, predictions, strict=True):
            boxes, labels = [], []
            for label, response in zip(names.values(), responses, strict=True):
                found = _locate_boxes(_locate_response_text(response), width, height)
                boxes.extend(found)
                labels.extend([label] * len(found))
            records.append({"boxes": boxes, "labels": labels})
        return super().format(records, names=names, **kwargs)

    def __call__(self, images, predictions, *, native=False, **kwargs):
        if not native:
            images = _normalize_output_images(images)
            if kwargs.get("image_sizes") is None:
                kwargs["image_sizes"] = self.image_sizes(images)
        results = super().__call__(images, predictions, native=native, **kwargs)
        if not native:
            for frame, answers in zip(results, predictions, strict=True):
                frame.metadata["raw_answers"] = [
                    _locate_response_text(answer) for answer in answers
                ]
                for box in frame:
                    box.metadata.update(score_kind="presence_only", native_score=None)
        return results


# A synchronous built-in wrapper returns the hook result unchanged. Never
# expose media bindings to standalone hooks or unrelated nested calls.
_yolo_batch = ContextVar("_yolo_batch", default=None)


def _packed_yolo_frames(images, predictions, names, metadata, binding=None):
    """Build managed frames from a homogeneous batch of six-column YOLO results.

    Return None for custom containers or vocabularies that need generic label
    resolution. Offsets refer to the unfiltered rows, including empty frames.
    """
    if not isinstance(predictions, (list, tuple)) or not isinstance(images, (list, tuple)):
        return None
    if not predictions or len(images) != len(predictions) or not isinstance(names, Mapping):
        return None

    chunks = []
    for result in predictions:
        data = getattr(getattr(result, "boxes", None), "data", None)
        if getattr(data, "ndim", None) != 2 or data.shape[1] != 6:
            return None
        chunks.append(data)

    first = chunks[0]
    if isinstance(first, np.ndarray) and all(isinstance(x, np.ndarray) for x in chunks):
        rows = (np.asarray(first) if len(chunks) == 1 and first.dtype.kind == "f" and first.itemsize <= 8
                else np.concatenate(chunks, axis=0, dtype=np.float64))
    elif type(first).__module__ == "torch":
        import torch

        if not all(isinstance(x, torch.Tensor) and x.device == first.device
                   and x.dtype == first.dtype for x in chunks):
            return None
        # A single host transfer avoids one CUDA synchronization per image.
        packed = torch.cat(chunks) if len(chunks) > 1 else first
        rows = to_numpy(packed)
        if rows.dtype.kind != "f":
            rows = rows.astype(np.float64, copy=False)
    else:
        return None

    # Cache only ordinary built-in vocabularies. Check content, including
    # insertion order (duplicate labels resolve to the last ID).
    cache = binding[2] if binding is not None else None
    key = None
    if cache is not None and type(names) is dict and all(
        type(k) is int and type(v) is str for k, v in names.items()
    ):
        key = tuple(names.items())
    if key is not None and cache.get("key") == key:
        registry, reverse = cache["tables"]
    else:
        registry = _names(names)
        reverse = {label: cid for cid, label in registry.items()}
        if key is not None:
            cache.update(key=key, tables=(registry, reverse))

    scores = rows[:, 4]
    if len(rows) <= 16:
        # Avoid dispatching multiple NumPy reductions for sparse frames.
        values = rows.tolist()
        for x1, y1, x2, y2, _, _ in values:
            if not (-math.inf < x1 < x2 < math.inf and -math.inf < y1 < y2 < math.inf):
                return None
        for _, _, _, _, score, cid in values:
            if not 0 <= score <= 1:
                raise ValueError("score must be a finite number between 0 and 1")
            if not 0 <= cid < 2147483648 or cid != int(cid):
                raise ValueError("class IDs must be non-negative int32 integers")
    else:
        valid = (np.isfinite(rows[:, :4]).all(axis=1)
                 & (rows[:, 2] > rows[:, 0]) & (rows[:, 3] > rows[:, 1]))
        if not valid.all():
            return None
        if not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("score must be a finite number between 0 and 1")
        raw_ids = rows[:, 5]
        if (not np.isfinite(raw_ids).all() or float(raw_ids.min()) < 0
                or float(raw_ids.max()) >= 2147483648 or not (raw_ids == np.floor(raw_ids)).all()):
            raise ValueError("class IDs must be non-negative int32 integers")
    ids = rows[:, 5].astype(np.int32)
    frames = []
    start = 0
    for position, (image, result, chunk) in enumerate(zip(images, predictions, chunks)):
        stop = start + len(chunk)
        cids = ids[start:stop]
        result_names = getattr(result, "names", None) or {}
        labels = []
        for cid in cids.tolist():
            label = result_names.get(cid)
            if not isinstance(label, str) or registry.get(cid) != label:
                return None
            labels.append(label)
        index = getattr(image, "frame_index", None)
        size = None
        if binding is not None:
            source, record = binding[0][position], binding[1][position]
            if record.processed_pixels is None and not record.trace:
                image, size = source, record.processed_size
                index = record.position if record.frame_index is None else record.frame_index
        # A video has one canonical source ID throughout this prediction.
        # Keep just the last path, never a reference to the image or reader.
        source_id = None
        video_path = None
        if (cache is not None and size is not None and image._is_video_frame
                and image._capture_id is None and image.path is not None):
            video_path = image.path
            if video_path == cache.get("video_path"):
                source_id = cache["video_id"]
        # Only labels present in this frame can survive vocabulary binding.
        # Retain the full mapping for standalone hooks and duplicate names.
        local = None
        if binding is not None and len(registry) == len(reverse):
            local = dict(zip(cids.tolist(), labels))
        # Each frame owns its arrays so keeping one result cannot pin the batch.
        frame = Detection._from_arrays(
            rows[start:stop, :4].astype(np.float64, copy=True),
            scores[start:stop].astype(np.float64, copy=True),
            ids if len(chunks) == 1 else cids.copy(),
            np.arange(len(chunk), dtype=np.int64), labels, next_uid=len(chunk),
            source=image, image_size=size, frame_index=position if index is None else index,
            metadata=metadata, source_id=source_id,
            registry=registry if local is None else local,
            label_ids=reverse if local is None else None,
        )
        if video_path is not None and source_id is None:
            cache.update(video_path=video_path, video_id=frame.source_id)
        frame._fresh_output = True
        frames.append(frame)
        start = stop
    return frames


class UltralyticsDetectionOutput(BaseOutputHook):
    """Format Ultralytics ``Results`` objects using a single host transfer per frame."""

    _backend_owned_output = True

    def split_native(self, predictions, expected_count):
        if isinstance(predictions, Iterator):
            try:
                return super().split_native(list(predictions), expected_count)
            finally:
                close = getattr(predictions, "close", None)
                if close is not None:
                    close()
        return super().split_native(predictions, expected_count)

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
        names: Optional[Mapping[int, Any] | Sequence[Any]] = None,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        if images is None:
            raise ValueError("Pass the source images alongside Ultralytics results")
        if type(self) is UltralyticsDetectionOutput and "format" not in vars(self):
            binding = None
            context = _yolo_batch.get()
            if context is not None and context[0] is self and context[1] is images:
                binding = context[2]
                _yolo_batch.set(None)
            frames = _packed_yolo_frames(
                _normalize_output_images(images), predictions, names, metadata, binding
            )
            if frames is not None:
                return frames
        return super().__call__(
            images,
            predictions,
            metadata=metadata,
            names=names,
            **kwargs,
        )

    @staticmethod
    def image_sizes(images: Any) -> list[tuple[int, int]]:
        """Return ``(width, height)`` sizes for normalized image inputs."""
        return [source_size(image) for image in _normalize_output_images(images)]

    @staticmethod
    def target_sizes(images: Any) -> list[tuple[int, int]]:
        """Return ``(height, width)`` target sizes for Hugging Face postprocessors."""
        return [source_size(image)[::-1] for image in _normalize_output_images(images)]

    def format(self, predictions: Any, **kwargs: Any) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        records: list[dict[str, Any]] = []
        for res in predictions:
            boxes = getattr(res, "boxes", None)
            if boxes is None:
                if getattr(res, "obb", None) is not None:
                    raise ValueError(
                        "UltralyticsDetectionOutput only supports 2D axis-aligned boxes, not OBB results"
                    )
                records.append(_empty_record())
                continue
            if not len(boxes):
                records.append(_empty_record())
                continue

            res_names = getattr(res, "names", {}) or {}
            shape = getattr(getattr(boxes, "data", None), "shape", None)
            if shape is not None and len(shape) == 2 and shape[1] == 6:
                packed = to_numpy(boxes.data, dtype=np.float64)
                xyxy = packed[:, :4]
                scores = packed[:, 4]
                cids = packed[:, 5].astype(np.int32, copy=False)
            elif all(hasattr(boxes, key) for key in ("xyxy", "conf", "cls")):
                # Tracked results insert a track ID before confidence.
                xyxy = to_numpy(boxes.xyxy, dtype=np.float64)
                scores = to_numpy(boxes.conf, dtype=np.float64)
                cids = to_numpy(boxes.cls, dtype=np.int32)
            elif shape is not None:
                raise ValueError(f"Unsupported YOLO boxes shape {shape}, expected Nx6 or xyxy/conf/cls")
            elif hasattr(boxes, "__iter__"):
                coords_list, scores_list, cids_list = [], [], []
                for box in boxes:
                    raw_xyxy = box.xyxy[0]
                    coords_list.append(
                        raw_xyxy.tolist()
                        if hasattr(raw_xyxy, "tolist")
                        else to_numpy(raw_xyxy, dtype=np.float64)
                    )
                    raw_conf = box.conf[0]
                    scores_list.append(
                        float(raw_conf.item() if hasattr(raw_conf, "item") else raw_conf)
                    )
                    raw_cls = box.cls[0]
                    cids_list.append(int(raw_cls.item() if hasattr(raw_cls, "item") else raw_cls))
                xyxy = np.array(coords_list, dtype=np.float64) if coords_list else _EMPTY_BOXES
                scores = np.array(scores_list, dtype=np.float64) if scores_list else _EMPTY_SCORES
                cids = np.array(cids_list, dtype=np.int32) if cids_list else _EMPTY_CIDS
            else:
                raise TypeError("Unsupported Ultralytics boxes container")

            labels = [res_names.get(int(cid), str(int(cid))) for cid in cids.tolist()]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


def _restore_keras_boxes(boxes: np.ndarray, size: tuple[int, int], converter: Any) -> np.ndarray:
    """Invert integer center crop/pad resize performed by a Keras image converter."""
    if boxes.size == 0 or converter is None:
        return boxes
    target = getattr(converter, "image_size", None)
    if target is None and hasattr(converter, "height") and hasattr(converter, "width"):
        target = (converter.height, converter.width)
    if target is None:
        return boxes
    width, height = size
    th, tw = target
    ox = oy = 0.0
    cw, ch = float(width), float(height)
    if getattr(converter, "crop_to_aspect_ratio", False):
        ch = float(max(min(height, int(width * th / tw)), 1))
        cw = float(max(min(width, int(height * tw / th)), 1))
        ox, oy = float((width - int(cw)) // 2), float((height - int(ch)) // 2)
    elif getattr(converter, "pad_to_aspect_ratio", False):
        ch = float(max(height, int(width * th / tw)))
        cw = float(max(width, int(height * tw / th)))
        ox, oy = -float((int(cw) - width) // 2), -float((int(ch) - height) // 2)
    out = boxes.copy()
    out[:, [0, 2]] = out[:, [0, 2]] * (cw / float(tw)) + ox
    out[:, [1, 3]] = out[:, [1, 3]] * (ch / float(th)) + oy
    return out


class KerasDetectionOutput(BaseOutputHook):
    """Format batched KerasCV / KerasHub detection dictionaries."""

    native_batch_keys = BaseOutputHook.native_batch_keys | {"bbox_regression", "cls_logits"}

    def __init__(self, *, box_format: str = "xyxy", normalized: bool = False) -> None:
        self.box_format = box_format
        self.normalized = normalized

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        images = _normalize_output_images(images)
        if kwargs.get("image_sizes") is None:
            kwargs["image_sizes"] = self.image_sizes(images)
        return super().__call__(images, predictions, **kwargs)

    def format(
        self,
        predictions: Any,
        *,
        image_sizes: Optional[Sequence[tuple[int, int]]] = None,
        image_converter: Any = None,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        box_format: Optional[str] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Mapping):
            raise TypeError("KerasDetectionOutput expects a batched dictionary")

        fmt = str(box_format or predictions.get("_bounding_box_format") or self.box_format).lower()
        b_np = to_numpy(
            predictions.get("boxes", predictions.get("detection_boxes")),
            dtype=np.float64,
        )
        s_np = to_numpy(
            predictions.get(
                "confidence",
                predictions.get("scores", predictions.get("detection_scores")),
            ),
            dtype=np.float64,
        )
        c_raw = predictions.get(
            "classes", predictions.get("labels", predictions.get("detection_classes"))
        )
        c_np = None if c_raw is None else to_numpy(c_raw, dtype=np.int32)
        n_raw = predictions.get("num_detections")
        n_np = None if n_raw is None else to_numpy(n_raw, dtype=np.int64)

        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        batch_size = len(b_np)
        for idx in range(batch_size):
            sample_b = b_np[idx]
            sample_s = s_np[idx]
            sample_c = c_np[idx] if c_np is not None else np.zeros(len(sample_s), dtype=np.int32)
            limit = min(
                int(n_np[idx]) if n_np is not None else len(sample_s),
                len(sample_b),
                len(sample_s),
                len(sample_c),
            )
            if limit <= 0:
                records.append(_empty_record())
                continue
            valid = (sample_s[:limit] >= 0.0) & (sample_c[:limit] >= 0)
            xyxy = convert_boxes(sample_b[:limit][valid], src_format=fmt, dst_format="xyxy")
            if self.normalized and image_sizes is not None:
                xyxy = scale_boxes(xyxy, image_sizes[idx], normalized=True)
            if image_converter is not None and image_sizes is not None:
                xyxy = _restore_keras_boxes(xyxy, image_sizes[idx], image_converter)
            scores = sample_s[:limit][valid]
            cids = sample_c[:limit][valid].astype(np.int32, copy=False)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class TFDetectionOutput(BaseOutputHook):
    """Format TensorFlow Object Detection API batched dictionaries (``yxyx`` norm, 1-indexed)."""

    def __init__(self, *, label_offset: int = -1, normalized: bool = True) -> None:
        self.label_offset = label_offset
        self.normalized = normalized

    native_shared_keys = frozenset({"input_shape"})

    def __call__(
        self,
        images: Any,
        predictions: Any,
        *,
        native: bool = False,
        **kwargs: Any,
    ) -> Any:
        if native:
            return predictions
        images = _normalize_output_images(images)
        if kwargs.get("image_sizes") is None:
            kwargs["image_sizes"] = self.image_sizes(images)
        return super().__call__(images, predictions, **kwargs)

    def format(
        self,
        predictions: Any,
        *,
        image_sizes: Sequence[tuple[int, int]],
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if not isinstance(predictions, Mapping):
            raise TypeError("TFDetectionOutput expects a batched dictionary")

        b_np = to_numpy(predictions["detection_boxes"], dtype=np.float64)
        s_np = to_numpy(predictions["detection_scores"], dtype=np.float64)
        c_np = to_numpy(predictions["detection_classes"], dtype=np.int32)
        n_np = to_numpy(predictions["num_detections"], dtype=np.int64)
        if len(b_np) != len(image_sizes):
            raise ValueError("TFDetectionOutput batch size must match image_sizes length")

        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        for idx in range(len(b_np)):
            limit = max(0, int(n_np[idx]))
            if limit == 0:
                records.append(_empty_record())
                continue
            xyxy = convert_boxes(b_np[idx, :limit], src_format="yxyx", dst_format="xyxy")
            xyxy = scale_boxes(xyxy, image_sizes[idx], normalized=self.normalized)
            scores = s_np[idx, :limit]
            cids = (c_np[idx, :limit] + self.label_offset).astype(np.int32, copy=False)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class Detectron2Output(BaseOutputHook):
    """Format Detectron2 ``Instances`` (post-processed to original image coordinates)."""

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        items = [predictions] if not isinstance(predictions, Sequence) else list(predictions)
        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        for inst in items:
            target = (
                inst["instances"] if isinstance(inst, Mapping) and "instances" in inst else inst
            )
            pred_boxes = getattr(target, "pred_boxes", None)
            if pred_boxes is None:
                records.append(_empty_record())
                continue
            raw_boxes = getattr(pred_boxes, "tensor", pred_boxes)
            xyxy = to_numpy(raw_boxes, dtype=np.float64)
            scores = to_numpy(getattr(target, "scores", _EMPTY_SCORES), dtype=np.float64)
            cids = to_numpy(getattr(target, "pred_classes", _EMPTY_CIDS), dtype=np.int32)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class MMDetectionOutput(BaseOutputHook):
    """Format MMDetection 3.x ``DetDataSample.pred_instances`` outputs."""

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        items = [predictions] if not isinstance(predictions, Sequence) else list(predictions)
        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        for sample in items:
            inst = getattr(sample, "pred_instances", sample)
            raw_boxes = getattr(inst, "bboxes", None)
            if raw_boxes is None:
                records.append(_empty_record())
                continue
            raw_boxes = getattr(raw_boxes, "tensor", raw_boxes)
            xyxy = to_numpy(raw_boxes, dtype=np.float64)
            scores = to_numpy(getattr(inst, "scores", _EMPTY_SCORES), dtype=np.float64)
            cids = to_numpy(getattr(inst, "labels", _EMPTY_CIDS), dtype=np.int32)
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records


class ConcatenatedDetectionOutput(BaseOutputHook):
    """Format PaddleDetection concatenated ``(bbox[N, 6], bbox_num[B])`` outputs."""

    def split_native(self, predictions: Any, expected_count: int) -> list[Any]:
        from ._inference import UnsupportedInference

        mapping = isinstance(predictions, Mapping)
        if mapping:
            bkey = "bbox" if "bbox" in predictions else "boxes"
            nkey = "bbox_num" if "bbox_num" in predictions else "boxes_num"
            if bkey not in predictions or nkey not in predictions:
                raise UnsupportedInference("Concatenated output requires boxes and per-image counts")
            boxes, numbers = predictions[bkey], predictions[nkey]
        elif isinstance(predictions, (tuple, list)) and len(predictions) == 2:
            boxes, numbers = predictions
        else:
            return super().split_native(predictions, expected_count)

        counts = to_numpy(numbers).reshape(-1)
        if (len(counts) != expected_count or counts.dtype.kind not in "iu"
                or np.any(counts < 0) or sum(map(int, counts)) != len(boxes)):
            raise UnsupportedInference("Invalid per-image counts for concatenated native boxes")
        out = []
        offset = 0
        for index, count in enumerate(counts):
            end = offset + int(count)
            part = boxes[offset:end]
            number = counts[index:index + 1].astype(np.int64)
            if mapping:
                out.append({**predictions, bkey: part, nkey: number})
            else:
                out.append((part, number))
            offset = end
        return out

    def __init__(self, *, layout: str = "cls_score_xyxy") -> None:
        if layout not in ("cls_score_xyxy", "xyxy_score_cls"):
            raise ValueError(f"Unsupported ConcatenatedDetectionOutput layout: {layout!r}")
        self.layout = layout

    def format(
        self,
        predictions: Any,
        *,
        names: Optional[Mapping[int, str] | Sequence[str]] = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        del kwargs
        if predictions is None:
            return []
        if isinstance(predictions, Mapping):
            bbox_raw = predictions["bbox"] if "bbox" in predictions else predictions["boxes"]
            num_raw = (
                predictions["bbox_num"] if "bbox_num" in predictions else predictions["boxes_num"]
            )
        elif isinstance(predictions, Sequence) and len(predictions) == 2:
            bbox_raw, num_raw = predictions
        else:
            raise TypeError(
                "ConcatenatedDetectionOutput expects (bbox, bbox_num) or {'bbox': ..., 'bbox_num': ...}"
            )

        bbox_np = to_numpy(bbox_raw, dtype=np.float64)
        counts = to_numpy(num_raw, dtype=np.int64).tolist()
        if any(c < 0 for c in counts):
            raise ValueError("bbox_num counts must be non-negative")
        if sum(counts) != (0 if bbox_np.size == 0 else len(bbox_np)):
            raise ValueError("sum(bbox_num) must equal total rows in bbox")

        name_map = _normalize_names(names) if names is not None else None
        records: list[dict[str, Any]] = []
        offset = 0
        for count in counts:
            if count == 0:
                records.append(_empty_record())
                continue
            chunk = bbox_np[offset : offset + count]
            offset += count
            if self.layout == "cls_score_xyxy":
                cids = chunk[:, 0].astype(np.int32, copy=False)
                scores = chunk[:, 1]
                xyxy = chunk[:, 2:6]
            else:
                xyxy = chunk[:, :4]
                scores = chunk[:, 4]
                cids = chunk[:, 5].astype(np.int32, copy=False)
            valid_cid = cids >= 0
            if not valid_cid.all():
                xyxy = xyxy[valid_cid]
                scores = scores[valid_cid]
                cids = cids[valid_cid]
            labels = [
                name_map.get(int(cid), str(int(cid))) if name_map else str(int(cid))
                for cid in cids.tolist()
            ]
            xyxy, scores, cids, labels = validate_boxes(xyxy, scores, cids, labels)
            records.append(
                {
                    "boxes": xyxy,
                    "scores": scores if scores is not None else _EMPTY_SCORES,
                    "labels": labels or [],
                    "class_ids": cids if cids is not None else _EMPTY_CIDS,
                }
            )
        return records

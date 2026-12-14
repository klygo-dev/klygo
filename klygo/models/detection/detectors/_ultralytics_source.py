"""Backend-owned source handling shared by Ultralytics detectors."""

from collections.abc import Mapping
from os import PathLike

from PIL import Image

from klygo import files
from klygo.media._lazy_media import _is_capture_source
from klygo.models.detection._inference import UnsupportedInference, is_prebatched_source


class UltralyticsSource:
    """Decode pixel-space boxes with the original pixels from Results."""

    _supports_hybrid = True
    _supports_backend_stream = True
    _supports_backend_batch = True

    def _validate_backend_source(self, source, mode):
        if type(source) is int and source >= 0:
            return
        super()._validate_backend_source(source, mode)
        if mode == "hybrid":
            items = (
                [item for batch in source for item in batch]
                if is_prebatched_source(source)
                else (list(source) if isinstance(source, (tuple, list)) else [source])
            )
            paths = [item for item in items if isinstance(item, (str, PathLike))]
            if paths and len(paths) != len(items):
                raise UnsupportedInference("Hybrid Ultralytics requires separate file and in-memory batches")
            if any(not _is_capture_source(item) and not files.exists(item) for item in paths):
                raise UnsupportedInference("Hybrid Ultralytics requires accessible paths or in-memory images")

    def _decode_backend_frame(self, result, source, index, names):
        pixels = getattr(result, "orig_img", None)
        shape = getattr(result, "orig_shape", None)
        result_names = getattr(result, "names", None)
        path = getattr(result, "path", None)
        boxes = getattr(result, "boxes", None)
        box_shape = getattr(boxes, "orig_shape", shape)
        if (pixels is None or shape is None or not path
                or getattr(pixels, "ndim", None) != 3 or pixels.shape[2] != 3
                or tuple(pixels.shape[:2]) != tuple(shape) or tuple(box_shape or ()) != tuple(shape)
                or not isinstance(result_names, Mapping) or not result_names):
            raise ValueError("Hybrid Ultralytics output lacks original pixels, paths, coordinates or class metadata")
        image = Image.fromarray(pixels[:, :, ::-1])
        image.frame_index = index
        path_input = isinstance(source, (str, PathLike))
        file_batch = isinstance(source, (tuple, list)) and any(
            isinstance(item, (str, PathLike)) for item in source
        )
        if path_input or file_batch:
            if files.is_file(path):
                image.path = path
            elif not _is_capture_source(source):
                raise ValueError("Hybrid Ultralytics could not resolve the result source path")
        records = self.output_hook.format([result], names=names)
        if any(int(cid) not in result_names for cid in records[0]["class_ids"]):
            raise ValueError("Hybrid Ultralytics output refers to an undeclared class ID")
        from klygo.models.detection.results import build_detections
        return build_detections([image], records, names=result_names)[0]

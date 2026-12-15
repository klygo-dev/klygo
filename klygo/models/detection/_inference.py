"""Shared inference ownership and capability validation."""

from collections.abc import Sequence
from os import PathLike

from PIL import Image

from klygo import files, media, validators
from klygo.media._lazy_media import _is_capture_source
from klygo.models.errors import InvalidConfigError


MODES = ("managed", "native", "hybrid", "raw")
BACKEND_INPUT = frozenset(("hybrid", "raw"))
BACKEND_OUTPUT = frozenset(("native", "raw"))


class UnsupportedInference(NotImplementedError):
    """A declared inference mode or execution capability is unavailable."""


def mode_name(mode):
    if not isinstance(mode, str) or mode not in MODES:
        raise InvalidConfigError(f"mode must be one of {MODES}")
    return mode


def select_modes(mode):
    if isinstance(mode, str):
        return (mode_name(mode),)
    if not isinstance(mode, Sequence) or not mode:
        raise InvalidConfigError("mode must be a mode name or a non-empty sequence of modes")
    return tuple(dict.fromkeys(mode_name(item) for item in mode))


def validate_execution(model, source, mode, supplied, options, unset):
    """Resolve execution defaults after validating caller-supplied ownership."""
    mode_name(mode)
    defaults = {
        "batch": 1, "workers": 1, "prefetch": 1, "sample_rate": 1,
        "max_frames": None, "indexed": None, "stream": False, "packed": False,
    }
    legacy = {"raw", "native", "model_stream"} & options.keys()
    if legacy:
        raise InvalidConfigError(f"Use mode and stream instead of {sorted(legacy)}")
    values = {key: defaults[key] if value is unset else value for key, value in supplied.items()}
    for key, minimum in (("batch", 1), ("workers", 0), ("prefetch", 0), ("sample_rate", 1)):
        validators.validate_count(values[key], key, minimum=minimum)
    if values["max_frames"] is not None:
        validators.validate_count(values["max_frames"], "max_frames")
    for key in ("indexed", "stream", "packed"):
        if supplied[key] is not unset:
            validators.validate_type(values[key], bool, key)

    if mode in BACKEND_INPUT:
        blocked = {"workers", "prefetch", "sample_rate", "max_frames", "indexed"}
        explicit = sorted(key for key in blocked if supplied[key] is not unset)
        if explicit:
            raise InvalidConfigError(f"{explicit} are unavailable in {mode} mode")
        finite_url = isinstance(source, str) and source.lower().startswith(("http://", "https://")) and (
            files.extension(source.partition("?")[0]).lower() in (*media.IMAGE_SUFFIXES, *media.VIDEO_SUFFIXES)
        )
        if (_is_capture_source(source) and not finite_url and not values["stream"]
                and model.native_source):
            raise InvalidConfigError("Backend capture sources require stream=True")
    else:
        if getattr(source, "is_stream", False):
            if supplied["stream"] is False:
                raise InvalidConfigError("stream=False conflicts with streaming input")
            values["stream"] = True
        if values["stream"] and values["indexed"]:
            raise InvalidConfigError("indexed=True conflicts with stream=True")
        if values["indexed"] is not None and not isinstance(source, (str, PathLike, media.MediaFrames)):
            raise InvalidConfigError("indexed requires a finite path or MediaFrames source")

    return values


def validate_capability(model, source, mode, *, stream, packed, explicit_batch):
    if packed and (mode in BACKEND_OUTPUT or stream):
        raise UnsupportedInference("packed=True requires materialized managed or hybrid results")
    if mode not in BACKEND_INPUT:
        return
    if mode == "hybrid" and not model._supports_hybrid:
        raise UnsupportedInference(f"{type(model).__name__} does not declare hybrid metadata")
    if stream and not model._supports_backend_stream:
        raise UnsupportedInference(f"{type(model).__name__} does not support backend streaming")
    if explicit_batch and not model._supports_backend_batch:
        raise UnsupportedInference(f"{type(model).__name__} does not support a backend batch option")
    model._validate_backend_source(source, mode)


def is_prebatched_source(source) -> bool:
    """Return True when ``source`` is a valid 2-level ``list[list]`` pre-batched input."""
    if not isinstance(source, (tuple, list)) or not source:
        return False
    if not any(isinstance(item, (tuple, list)) for item in source):
        return False
    if not all(isinstance(item, (tuple, list)) and len(item) > 0 for item in source):
        raise InvalidConfigError("Pre-batched source must be a non-empty sequence of non-empty batches")
    for batch in source:
        if any(isinstance(item, (tuple, list)) for item in batch):
            raise InvalidConfigError("Nested batches deeper than list[list] are not supported")
    return True


def backend_source_supported(source, *, paths, _depth: int = 0):
    if type(source) is int and source >= 0:
        return paths
    if isinstance(source, (str, PathLike)):
        return paths
    if type(source).__name__ in ("LazyImage", "MediaFrames"):
        return False
    if isinstance(source, Image.Image) or getattr(source, "ndim", None) in (2, 3, 4):
        return True
    if isinstance(source, (tuple, list)):
        if not source or _depth >= 2:
            return False
        has_nested = any(isinstance(item, (tuple, list)) for item in source)
        if has_nested:
            if _depth != 0 or not all(isinstance(item, (tuple, list)) and len(item) > 0 for item in source):
                return False
        return all(backend_source_supported(item, paths=paths, _depth=_depth + 1) for item in source)
    return False

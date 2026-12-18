"""Shared inference ownership, source control, and capability validation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from klygo import media, validators
from klygo.models.errors import InvalidConfigError

MODES = ("managed", "native")
BACKEND_OUTPUT = frozenset(("native",))

SOURCE_OPTIONS = (
    "stream",
    "indexed",
    "recursive",
    "start",
    "stop",
    "sample_rate",
    "max_frames",
    "buffer_size",
    "overflow",
    "timeout",
)

_REMOVED_KWARGS = frozenset({"mode", "raw", "hybrid", "vid_stride", "model_stream"})
_VALID_INPUT_COLORS = frozenset({"bgr", "rgb", "bgra", "rgba", "gray", "hsv", "lab", "hls"})
_VALID_INPUT_KEYS = frozenset({"color", "contiguous"})


class UnsupportedInference(NotImplementedError):
    """A declared inference execution capability is unavailable."""


def select_modes(mode: Any) -> tuple[str, ...]:
    """Validate and deduplicate benchmark mode selections (``managed`` / ``native``)."""
    if isinstance(mode, str):
        if mode not in MODES:
            raise InvalidConfigError(f"mode must be one of {MODES}")
        return (mode,)
    if not isinstance(mode, Sequence) or not mode:
        raise InvalidConfigError("mode must be a mode name or a non-empty sequence of modes")
    out = []
    for item in mode:
        if not isinstance(item, str) or item not in MODES:
            raise InvalidConfigError(f"mode must be one of {MODES}")
        if item not in out:
            out.append(item)
    return tuple(out)


def validate_input_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Read and validate ``details.input`` metadata for a detector."""
    details = (metadata or {}).get("details")
    raw = details.get("input") if isinstance(details, Mapping) else None
    if raw is None:
        return {"color": "bgr", "contiguous": False}
    if not isinstance(raw, Mapping):
        raise InvalidConfigError("details.input must be a mapping when provided")
    unknown = sorted(set(raw.keys()) - _VALID_INPUT_KEYS)
    if unknown:
        raise InvalidConfigError(
            f"Unsupported details.input key(s): {unknown}; allowed keys are {sorted(_VALID_INPUT_KEYS)}"
        )
    color = raw.get("color", "bgr")
    if not isinstance(color, str) or color.lower() not in _VALID_INPUT_COLORS:
        raise InvalidConfigError(
            f"details.input.color must be one of {sorted(_VALID_INPUT_COLORS)}"
        )
    contiguous = raw.get("contiguous", False)
    if not isinstance(contiguous, bool):
        raise InvalidConfigError("details.input.contiguous must be a bool")
    return {"color": color.lower(), "contiguous": contiguous}


def validate_execution(
    source: Any,
    *,
    native: Any,
    packed: Any,
    batch: Any,
    workers: Any,
    prefetch: Any,
    source_supplied: Mapping[str, Any],
    extra_kwargs: Mapping[str, Any],
    unset: Any,
) -> dict[str, Any]:
    """Validate predict() controls before opening or reading any source."""
    removed = sorted(_REMOVED_KWARGS & set(extra_kwargs.keys()))
    if removed:
        raise InvalidConfigError(
            f"Removed predict() option(s): {removed}. Use native=False|True and media.load() source options instead."
        )

    validators.validate_type(native, bool, "native")
    validators.validate_type(packed, bool, "packed")
    validators.validate_count(batch, "batch", minimum=1)
    validators.validate_count(workers, "workers", minimum=0)
    validators.validate_count(prefetch, "prefetch", minimum=0)

    is_media_frames = isinstance(source, media.MediaFrames)
    if is_media_frames:
        explicit_source = [key for key in SOURCE_OPTIONS if source_supplied[key] is not unset]
        if explicit_source:
            raise InvalidConfigError(
                f"Source option(s) {explicit_source} cannot be passed with an existing MediaFrames; "
                "configure them in media.load() instead."
            )
        effective_stream = bool(source.is_stream)
        if packed and (native or effective_stream):
            raise UnsupportedInference(
                "packed=True requires materialized managed results (native=False, stream=False)"
            )
        return {
            "native": native,
            "packed": packed,
            "batch": batch,
            "workers": workers,
            "prefetch": prefetch,
            "stream": effective_stream,
            "source_kwargs": {},
        }

    defaults: dict[str, Any] = {
        "stream": False,
        "indexed": False,
        "recursive": False,
        "start": 0,
        "stop": None,
        "sample_rate": 1,
        "max_frames": None,
        "buffer_size": 0,
        "overflow": "block",
        "timeout": None,
    }
    resolved_source = {
        key: defaults[key] if source_supplied[key] is unset else source_supplied[key]
        for key in SOURCE_OPTIONS
    }
    effective_stream = bool(resolved_source["stream"])
    if packed and (native or effective_stream):
        raise UnsupportedInference(
            "packed=True requires materialized managed results (native=False, stream=False)"
        )
    return {
        "native": native,
        "packed": packed,
        "batch": batch,
        "workers": workers,
        "prefetch": prefetch,
        "stream": effective_stream,
        "source_kwargs": resolved_source,
    }

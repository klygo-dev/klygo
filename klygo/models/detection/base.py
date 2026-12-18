"""Specialized base class for object detection tasks (`klygo.models.detection.base`).

LAYER 2: Task engine interface and implementation managing multi-source resolution
via media.load, batching loop, progress bar tracking, external timing, hardware dispatch,
export, and benchmark workflows.
"""

import inspect
import itertools
import math
import statistics
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from copy import copy
from threading import Event
from typing import Any, Callable, Dict, List, Optional, Sequence, Union

import PIL.Image

from klygo import validators
from klygo.models import utils
from klygo.models.base import BaseModel
from klygo.models.detection._inference import (
    SOURCE_OPTIONS,
    UnsupportedInference,
    select_modes,
    validate_execution,
    validate_input_metadata,
)
from klygo.models.detection.hooks import ClassPrompt, TextPrompt
from klygo.models.detection.results import Detection, Detections
from klygo.models.errors import InvalidConfigError
from klygo.utils.progress import ProgressBar

__all__ = ["Detector"]

_UNSET = object()
_CACHED_MODULES: Optional[tuple[Any, Any, Any, Any]] = None


class _PredictionStream:
    """Session-owning stream iterator that releases locks even if closed before first next()."""

    def __init__(
        self,
        detector: Any,
        token: object,
        images: Any,
        owned_source: bool,
        generator_factory: Callable[[], Any],
    ) -> None:
        self._detector = detector
        self._token = token
        self._images = images
        self._owned_source = owned_source
        self._factory = generator_factory
        self._gen: Any = None
        self._closed = False

    def __iter__(self) -> "_PredictionStream":
        return self

    def __enter__(self) -> "_PredictionStream":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def __next__(self) -> Any:
        if self._closed:
            raise StopIteration
        if self._gen is None:
            self._gen = self._factory()
        try:
            return next(self._gen)
        except StopIteration:
            self.close()
            raise
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Idempotently stop streaming, release the detector lock, and close owned sources."""
        if self._closed:
            return
        self._closed = True
        gen, self._gen = self._gen, None
        try:
            if gen is not None:
                try:
                    gen.close()
                except Exception:
                    pass
        finally:
            try:
                if self._owned_source:
                    close_fn = getattr(self._images, "close", None)
                    if callable(close_fn):
                        close_fn()
            finally:
                if self._detector._active_stream is self._token:
                    self._detector._active_stream = None


def _runtime_modules():
    """Cache lazy top-level modules used during detection packing."""
    global _CACHED_MODULES
    if _CACHED_MODULES is None:
        import numpy as np

        from klygo import media, preprocessing
        from klygo.models.detection import results as outputs

        _CACHED_MODULES = (np, media, outputs, preprocessing)
    return _CACHED_MODULES


def _clone_flat(value: Any) -> Any:
    """Fast copy for metadata mappings containing nested containers of scalars."""
    if isinstance(value, dict):
        return {k: _clone_flat(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_flat(v) for v in value]
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return utils.clone_value(value)


_LOADING_OPTIONS = {
    "token",
    "use_auth_token",
    "trust_remote_code",
    "cache_dir",
    "revision",
    "local_files_only",
    "low_cpu_mem_usage",
    "device_map",
    "torch_dtype",
    "dtype",
    "default_classes",
}


def _materialize_model_image(image: Any, input_format: str = "pil") -> Any:
    """Decode one model input according to ``input_format`` without replacing its lazy proxy."""
    if input_format == "raw":
        return image

    from klygo import media

    if input_format in ("bgr", "rgb"):
        import numpy as np
        pixels = media.to_array(image, color=input_format)
        return np.ascontiguousarray(pixels) if input_format == "bgr" else pixels
    return media.to_pil(image, color="rgb")


def _materialize_model_images(
    images: Sequence[Any], input_format: str = "pil"
) -> List[Any]:
    """Give model backends real images in the requested format without replacing lazy proxies."""
    return [
        _materialize_model_image(image, input_format=input_format) for image in images
    ]


def _prepared_batches(
    images: Any,
    batch: int,
    workers: int,
    prefetch: int,
    input_format: str = "pil",
):
    """Yield ordered source batches and decoded pixels with bounded read-ahead."""
    from klygo import media

    iterator = iter(images)

    def materialize(image: Any) -> Any:
        return _materialize_model_image(image, input_format=input_format)

    def parts():
        while True:
            part = list(itertools.islice(iterator, batch))
            if not part:
                return
            yield part

    batches = iter(parts())
    try:
        count = len(images)
    except (TypeError, AttributeError):
        count = getattr(images, "total_frames", None)
    if (
        workers == 0
        or prefetch == 0
        or (count is not None and count <= batch and (workers == 1 or count <= 1))
    ):
        try:
            for part in batches:
                yield part, [materialize(image) for image in part]
        finally:
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        return

    source_prepares_pixels = (
        bool(getattr(images, "_predicates", ()))
        or bool(getattr(images, "_preprocessing_ops", ()))
        or getattr(images, "_motion_threshold", None) is not None
        or getattr(images, "_deduplicate_threshold", None) is not None
    )
    if batch == 1 and workers == 1 and not source_prepares_pixels:
        # One ordered worker already serializes video reads. Avoid a second
        # executor and a completed intermediate Future on every default frame.
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="klygo-decode")
        pending_single: deque[tuple[Any, Future[Any]]] = deque()
        exhausted = object()

        def submit_one() -> bool:
            image = next(iterator, exhausted)
            if image is exhausted:
                return False
            pending_single.append((image, executor.submit(materialize, image)))
            return True

        try:
            for _ in range(prefetch + 1):
                if not submit_one():
                    break
            while pending_single:
                image, future = pending_single.popleft()
                yield [image], [future.result()]
                submit_one()
        finally:
            for _image, future in pending_single:
                future.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            close = getattr(iterator, "close", None)
            if callable(close):
                close()
        return

    stopped = Event()
    serial_batches = (
        workers == 1
        and input_format == "bgr"
        and getattr(images, "source_type", None) == "video"
        and not source_prepares_pixels
    )
    executor = (
        None
        if serial_batches
        else ThreadPoolExecutor(max_workers=workers, thread_name_prefix="klygo-decode")
    )
    producer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="klygo-source")
    pending: deque[Future[Any]] = deque()

    def prepare_video(image: Any, decoded: Any) -> Any:
        # Keep temporary pixels off the source proxy retained by Detections.
        proxy = media.LazyImage(image)
        proxy._image = decoded
        prepared = materialize(proxy)
        image._preprocessing_trace = proxy._preprocessing_trace
        image._cached_size = proxy._cached_size
        image._cached_mode = proxy._cached_mode
        return prepared

    def submit_batch():
        if stopped.is_set():
            return None
        part = next(batches, None)
        if part is None:
            return None
        if serial_batches:
            # Keep source iteration and pixel preparation together off the
            # inference thread, without per-image Futures or a second pool.
            prepared = []
            for image in part:
                if stopped.is_set():
                    return None
                prepared.append(materialize(image))
            return part, prepared
        futures = []
        for image in part:
            if stopped.is_set():
                return None
            if isinstance(image, media.LazyImage) and image.frame_index is not None:
                # Only this producer touches video readers. Worker scheduling
                # cannot reorder reads or cause backward seeks on shared readers.
                decoded = image._load_array(cache=False)
                if (
                    input_format == "bgr"
                    and not image._instructions
                    and not image._preprocessing_ops
                ):
                    # Already in OpenCV BGR format: avoid another task,
                    # source proxy, and thread hand-off for this common case.
                    ready = Future()
                    ready.set_result(decoded)
                    futures.append(ready)
                else:
                    futures.append(executor.submit(prepare_video, image, decoded))
            else:
                futures.append(executor.submit(materialize, image))
        return part, futures

    try:
        # One batch is consumed now; prefetch bounds the batches ahead of it.
        pending.extend(producer.submit(submit_batch) for _ in range(prefetch + 1))
        while pending:
            submitted = pending.popleft().result()
            if submitted is None:
                break
            part, futures = submitted
            prepared = (
                futures if serial_batches else [future.result() for future in futures]
            )
            yield part, prepared
            pending.append(producer.submit(submit_batch))
    finally:
        stopped.set()
        for future in pending:
            future.cancel()
        producer.shutdown(wait=True, cancel_futures=True)
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        close = getattr(iterator, "close", None)
        if callable(close):
            close()


def _values_match(left: Any, right: Any) -> bool:
    """Compare configuration values without leaking array truth-value errors."""
    try:
        comparison = left == right
    except Exception:
        return False
    if isinstance(comparison, bool):
        return comparison
    try:
        reducer = getattr(comparison, "all", None)
        if callable(reducer):
            comparison = reducer()
        return bool(comparison)
    except (TypeError, ValueError, RuntimeError):
        return False


class Detector(BaseModel):
    """Backend-neutral detector wrapper for image and video prediction.

    Subclasses implement ``forward`` with
    shared option resolution and output-building helpers while inheriting the
    prediction lifecycle. One instance supports one active inference session;
    each inference thread owns its instances. Exhaust or close a stream before
    reusing the instance, and preserve native backend thread-affinity rules.
    """

    input_format: str = "pil"
    native_source: bool = False
    _supports_hybrid = False
    _supports_backend_stream = False
    _supports_backend_batch = False
    _supports_device_map = False

    def __init__(
        self,
        metadata: Optional[Dict[str, Any]] = None,
        backend: Optional[str] = None,
        model_id: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            metadata=metadata,
            backend=backend,
            model_id=model_id,
            **kwargs,
        )
        model_options = self.metadata.get("model", {})
        if "names" in model_options:
            raise ValueError(
                "Model names are derived from the native model or pretrained vocabulary"
            )
        if (
            model_options.get("device") is not None
            and model_options.get("device_map") is not None
        ):
            raise ValueError("Pass either device or device_map, not both")
        if (
            model_options.get("device_map") is not None
            and not self._supports_device_map
        ):
            raise ValueError(f"{type(self).__name__} does not support device_map")
        self.model: Any = None
        self.names: Dict[int, Optional[str]] = {}
        self._predict_config = {"prompt": None}
        self._input_config = validate_input_metadata(self.metadata)
        self._active_stream: Any = None

    def _validate_input_contract(self, input_cfg: Dict[str, Any]) -> None:
        """Ensure wrappers with an input_hook receive BGR at the Detector-to-hook boundary."""
        if getattr(self, "input_hook", None) is not None and input_cfg.get("color", "bgr") != "bgr":
            raise InvalidConfigError(
                f"{type(self).__name__} defines an input_hook and requires 'bgr' at the Detector-to-hook boundary "
                f"(got details.input.color={input_cfg.get('color')!r})"
            )

    def _split_native_batch(self, payload: Any, expected_count: int) -> List[Any]:
        """Split one batch native payload into ``expected_count`` per-image items."""
        hook = getattr(self, "output_hook", None)
        if hook is not None and hasattr(hook, "split_native"):
            return hook.split_native(payload, expected_count)
        from ._hooks_outputs import BaseOutputHook

        return BaseOutputHook().split_native(payload, expected_count)

    # =========================================================================
    # 1. CORE INFERENCE API (predict, __call__, forward)
    # =========================================================================

    def predict(
        self,
        source: Any,
        prompt: Any = _UNSET,
        native: bool = False,
        packed: bool = False,
        stream: Any = _UNSET,
        indexed: Any = _UNSET,
        recursive: Any = _UNSET,
        start: Any = _UNSET,
        stop: Any = _UNSET,
        sample_rate: Any = _UNSET,
        max_frames: Any = _UNSET,
        buffer_size: Any = _UNSET,
        overflow: Any = _UNSET,
        timeout: Any = _UNSET,
        batch: int = 1,
        workers: int = 1,
        prefetch: int = 1,
        verbose: bool = True,
        **kwargs,
    ) -> Any:
        """Run detection on ``source`` using shared ``media.load()`` and ``media.batches()``.

        Returns ``Detections`` (or streaming ``Detections``) when ``native=False``,
        and a flat per-image ``list`` (or ``Iterator``) when ``native=True``.
        Boxes remain in preprocessed coordinates until ``restore()`` is called.
        """
        validators.validate_type(verbose, bool, "verbose")
        if self._active_stream is not None:
            raise RuntimeError(
                "Another prediction stream is already active on this detector; exhaust or close it first."
            )

        source_supplied = {
            "stream": stream,
            "indexed": indexed,
            "recursive": recursive,
            "start": start,
            "stop": stop,
            "sample_rate": sample_rate,
            "max_frames": max_frames,
            "buffer_size": buffer_size,
            "overflow": overflow,
            "timeout": timeout,
        }
        execution = validate_execution(
            source,
            native=native,
            packed=packed,
            batch=batch,
            workers=workers,
            prefetch=prefetch,
            source_supplied=source_supplied,
            extra_kwargs=kwargs,
            unset=_UNSET,
        )
        effective_stream = execution["stream"]
        metadata, prompts = self._resolve_prediction(prompt, kwargs)
        input_cfg = validate_input_metadata(metadata)
        self._validate_input_contract(input_cfg)

        from klygo import media

        owned_source = not isinstance(source, media.MediaFrames)
        if owned_source:
            images = media.load(source, **execution["source_kwargs"])
        else:
            images = source

        source_type = getattr(images, "source_type", "frames")
        previous = self._snapshot_prediction_state()
        previous_config = self._predict_config

        try:
            with self._use_metadata(metadata):
                names = self._session_prompt(prompts)
            if not effective_stream:
                frames: List[Any] = []
                prediction_snapshot = self._config_snapshot(metadata, prompts)
                total_items = len(images) if hasattr(images, "__len__") and not getattr(images, "is_stream", False) else None
                with (
                    self._prediction_session(metadata) as infer,
                    media.batches(
                        images,
                        batch=batch,
                        workers=workers,
                        prefetch=prefetch,
                        format="numpy",
                        color=input_cfg["color"],
                        contiguous=input_cfg["contiguous"],
                        stack=False,
                        drop_last=False,
                    ) as batch_iter,
                    ProgressBar(
                        total=total_items, desc="Predict", unit="frame",
                        verbose=verbose, colour="cyan",
                    ) as progress,
                ):
                    for item in batch_iter:
                        output = self._infer_batch(
                            item.sources,
                            prompts,
                            metadata,
                            0,
                            1,
                            prepared_images=item.data,
                            batch_records=item.records,
                            prediction_snapshot=prediction_snapshot,
                            inference=infer,
                            vocabulary=names,
                            native=native,
                        )
                        frames.extend(output)
                        progress.update(len(item))
                result = (
                    frames
                    if native
                    else Detections(
                        frames,
                        metadata={
                            "source_type": source_type,
                            "fps": getattr(images, "fps", 30.0),
                        },
                        packed=packed,
                    )
                )
        except Exception:
            self._restore_prediction_state(previous)
            if owned_source:
                close_fn = getattr(images, "close", None)
                if callable(close_fn):
                    close_fn()
            raise
        finally:
            if not effective_stream and owned_source:
                close_fn = getattr(images, "close", None)
                if callable(close_fn):
                    close_fn()

        self._remember_prediction(metadata, prompts)
        if not effective_stream:
            return result

        names = dict(names)
        total = getattr(images, "total_frames", None)
        if not getattr(images, "is_stream", False) and total is None and hasattr(images, "__len__"):
            total = len(images)

        prediction_snapshot = self._config_snapshot(metadata, prompts)
        stream_metadata = None
        token = object()
        self._active_stream = token

        def generate():
            first_batch = True
            try:
                with (
                    self._prediction_session(metadata) as session_infer,
                    media.batches(
                        images,
                        batch=batch,
                        workers=workers,
                        prefetch=prefetch,
                        format="numpy",
                        color=input_cfg["color"],
                        contiguous=input_cfg["contiguous"],
                        stack=False,
                        drop_last=False,
                    ) as batch_iter,
                ):
                    for item in batch_iter:
                        if first_batch and stream_metadata is not None:
                            stream_metadata["fps"] = getattr(images, "fps", 30.0)
                            first_batch = False
                        out_items = self._infer_batch(
                            item.sources,
                            prompts,
                            metadata,
                            0,
                            1,
                            prepared_images=item.data,
                            batch_records=item.records,
                            prediction_snapshot=prediction_snapshot,
                            inference=session_infer,
                            vocabulary=names,
                            native=native,
                        )
                        yield from out_items
            except Exception:
                self._predict_config = previous_config
                self._restore_prediction_state(previous)
                raise
            finally:
                if self._active_stream is token:
                    self._active_stream = None
                if owned_source:
                    close_fn = getattr(images, "close", None)
                    if callable(close_fn):
                        close_fn()

        stream_obj = _PredictionStream(
            self, token, images, owned_source, generate
        )
        if native:
            return stream_obj

        result_stream = Detections(
            stream_obj,
            metadata={
                "source_type": source_type,
                "fps": getattr(images, "fps", 30.0),
                "requested_total_frames": total,
            },
            stream=True,
        )
        stream_metadata = result_stream.metadata
        return result_stream

    def predict_native(
        self,
        source: Any,
        prompt: Any = _UNSET,
        *,
        metadata: Optional[Dict[str, Any]] = None,
        verbose: bool = True,
        **kwargs,
    ) -> Any:
        """Compatibility alias for ``predict(source, native=True, ...)``."""
        del metadata
        return self.predict(source, prompt=prompt, native=True, verbose=verbose, **kwargs)

    def _validate_backend_source(self, source, mode):
        if not backend_source_supported(source, paths=self.native_source):
            raise UnsupportedInference(f"{type(self).__name__} cannot use this source in {mode} mode")

    def _predict_backend(self, source, metadata, prompts, *, mode, stream, packed, verbose, backend_options):
        """Dispatch to the backend once and optionally decode each native result."""
        previous = self._snapshot_prediction_state()
        previous_config = self._predict_config
        with self._use_metadata(metadata):
            names = self._session_prompt(prompts)
        snapshot = self._config_snapshot(metadata, prompts) if mode == "hybrid" else None
        decode_native = bool(getattr(getattr(self, "output_hook", None), "_backend_owned_output", False))
        from ._inference import is_prebatched_source
        batches = source if is_prebatched_source(source) else None

        cached_verbose = getattr(type(self), "_forward_accepts_verbose", None)

        @contextmanager
        def payload(batch_source):
            try:
                with self._prediction_session(metadata) as infer:
                    if infer == self.forward and cached_verbose is not None:
                        accepts_verbose = cached_verbose
                    else:
                        parameters = inspect.signature(infer).parameters
                        accepts_verbose = "verbose" in parameters or any(
                            item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values()
                        )
                        if infer == self.forward:
                            type(self)._forward_accepts_verbose = accepts_verbose
                    options = {**backend_options, "native": mode == "raw" or decode_native}
                    if accepts_verbose:
                        options["verbose"] = verbose
                    cloned_prompt = None if prompts is None else utils.clone_value(prompts)
                    with self._use_metadata(metadata):
                        result = infer(images=batch_source, prompt=cloned_prompt, **options)
                    try:
                        yield result
                    finally:
                        close = getattr(result, "close", None)
                        if (stream or mode == "hybrid") and callable(close):
                            close()
            except Exception:
                self._predict_config = previous_config
                self._restore_prediction_state(previous)
                raise

        def decode(result, batch_source, index):
            frame = (
                self.output_hook(
                    None,
                    [result],
                    native=False,
                    names=names,
                    frame_index=index,
                    source=batch_source,
                )[0]
                if decode_native
                else result
            )
            validators.validate_type(frame, Detection, "hybrid frame")
            self._bind_vocabulary(frame, names)
            self._annotate_frame(frame, metadata, prompts, snapshot)
            return frame

        def generate(batch_sources):
            for batch_source in batch_sources:
                with payload(batch_source) as result:
                    iterator = iter(result)
                    try:
                        index = 0
                        while True:
                            with self._use_metadata(metadata):
                                try:
                                    row = next(iterator)
                                except StopIteration:
                                    break
                            yield row if mode == "raw" else decode(row, batch_source, index)
                            index += 1
                    finally:
                        close = getattr(iterator, "close", None)
                        if iterator is not result and callable(close):
                            close()

        if stream:
            result = generate(batches if batches is not None else (source,))
            if mode == "hybrid":
                result = Detections(result, stream=True)
        elif batches is not None:
            if mode == "hybrid":
                frames = []
                for batch_source in batches:
                    with payload(batch_source) as batch_out:
                        for index, row in enumerate(batch_out):
                            frames.append(decode(row, batch_source, index))
                result = Detections(frames, packed=packed)
            else:
                result = []
                for batch_source in batches:
                    with payload(batch_source) as batch_out:
                        result.append(batch_out)
        else:
            with payload(source) as result:
                if mode == "hybrid":
                    result = Detections(
                        [decode(row, source, index) for index, row in enumerate(result)], packed=packed,
                    )
        self._remember_prediction(metadata, prompts)
        return result

    def __call__(self, source: Any, *args, **kwargs) -> Union[Detections, Any]:
        """Run :meth:`predict` using callable model syntax."""
        return self.predict(source, *args, **kwargs)

    def forward(
        self,
        images: List[PIL.Image.Image],
        prompt: Optional[List[str]] = None,
        native: bool = False,
        **kwargs,
    ) -> Any:
        """Return original model output when native, otherwise managed detection frames."""
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement 'forward(self, images, prompt=None, native=False)'"
        )

    # =========================================================================
    # 2. PROPERTIES, LIFECYCLE & BENCHMARK
    # =========================================================================

    @property
    def predict_config(self) -> Dict[str, Any]:
        """Return an independent snapshot of defaults and remembered overrides."""
        metadata, prompt = self._resolve_prediction(_UNSET, {}, validate=False)
        return self._config_snapshot(metadata, prompt)

    def warmup(self) -> None:
        """Warm up with current settings without remembering temporary changes."""
        dummy_img = PIL.Image.new("RGB", (640, 640), color=(100, 100, 100))
        self.benchmark(
            dummy_img,
            iterations=1,
            warmup=0,
            preset=None,
            device=None,
            dtype=None,
            device_map=None,
            timeout=600,
            allow_remote_code=False,
            seed=42,
            save_outputs=False,
            verbose=False,
        )

    def benchmark(
        self,
        source: Optional[Any] = None,
        prompt: Any = _UNSET,
        iterations: Optional[int] = None,
        warmup: Optional[int] = None,
        *,
        device: Any = _UNSET,
        dtype: Any = _UNSET,
        device_map: Any = _UNSET,
        timeout: Any = _UNSET,
        allow_remote_code: Any = _UNSET,
        preset: Any = _UNSET,
        video_source: Any = None,
        modules: Optional[Sequence[str]] = None,
        seed: Any = _UNSET,
        save: Any = None,
        resume: bool = False,
        verbose: Any = _UNSET,
        max_log_lines: Any = _UNSET,
        log_interval: Any = _UNSET,
        save_outputs: Any = _UNSET,
        save_logs: Any = _UNSET,
        log_timezone: Any = _UNSET,
        log_color: Any = _UNSET,
        cache: Any = _UNSET,
        cache_dir: Any = _UNSET,
        target: Any = None,
        batch: Any = None,
        workers: Any = None,
        prefetch: Any = None,
        stream: Any = _UNSET,
        paths: Any = None,
        mode: Any = _UNSET,
        packed: Any = _UNSET,
        **kwargs,
    ) -> Dict[str, Any]:
        """Measure latency, compatibility or representative performance and accuracy.

        Parameters
        ----------
        source : object, optional
            Finite image source. Compatibility requires at least two supplied images.
        prompt : object, optional
            Registered model prompt; omission retains the current prompt.
        iterations, warmup : int, optional
            Latency defaults are 20 and 5. Compatibility requires 1 and 0.
            Representative defaults are 3 full-dataset repetitions and 5 warmup batches.
        device, dtype, device_map : object or list, optional
            Reload temporary models from effective metadata for runtime choices.
            Non-null maps own placement. With a scalar seed, omitting all three
            measures this instance.
        timeout : float, default=600
            Hard deadline per temporary configuration, including loading.
        allow_remote_code : bool, default=False
            Permit remote model code when reloading temporary models.
        preset : {None, "compatibility", "representative"}, optional
            None measures the prepared-input pipeline; compatibility exercises
            prediction contracts through independently selectable modules. Representative
            compares raw/native/managed paths and mAP; source=None uses COCO128.
        video_source : path-like, optional
            Compatibility video containing at least five decoded frames.
            Omit both sources to use the default real-image and video workload.
        modules : sequence of str, optional
            Compatibility module names. See the benchmark reference for choices.
        seed : int or list of int, default=42
            Scoped seed; a list reloads temporary models for each seed.
        save : path-like, optional
            Report directory; existing checkpoints require resume=True.
        resume : bool, default=False
            Reuse completed cases only when their manifest matches.
        verbose : bool, default=True
            Display a bounded rolling compatibility status line.
        max_log_lines : int, default=25
            Maximum recent lines in the live display.
        log_interval : float, default=1
            Positive finite display refresh interval in seconds.
        save_outputs : bool, default=False
            Save annotated compatibility outputs or representative case images; requires save.
        save_logs : bool, default=True
            Append timestamped progress log lines to ``benchmark.log`` inside ``save`` when ``save`` is set.
        log_timezone : int, float, tzinfo, or None, default=None
            UTC hour offset (e.g. ``7`` for UTC+7), ``tzinfo``, or ``None`` for local system time.
        log_color : bool, default=False
            Enable ANSI colorized status tags in interactive notebook and TTY logs.
        cache : bool, default=True
            Reuse cached default compatibility inputs when valid; re-download if missing, corrupted, or ``False``.
        cache_dir : path-like, optional
            Directory storing downloaded UUIDv4 dataset folders (defaults to the current directory ``"."`` when ``cache=True``). Disallowed when ``cache=False`` or when both ``source`` and ``video_source`` are provided.
        target : Detections or path-like, optional
            Representative ground truth, aligned to source order and image sizes.
            Omit when source is a labeled collection/directory or None (COCO128).
        batch, workers, prefetch : int or list of int, optional
            Representative batch/scheduling grid, defaulting to one each.
            Workers and prefetch may be zero. Native/Managed use scheduling; Raw uses external batches.
        mode : str or sequence of str, optional
            Compatibility mode selection. Defaults to all four inference modes.
        stream : bool or list of bool, optional
            Compatibility True covers both states. Representative retains its streaming grid.
        packed : bool, default=True
            Compatibility True covers both states. False covers non-packed only.
        paths : sequence of str, optional
            Representative paths; defaults to raw, native and managed.
        **kwargs : object
            Registered inference overrides, scoped to this benchmark.

        Returns
        -------
        dict
            Latency statistics, suite cases with stage/performance/mAP details, or aggregate runtime/seed outcomes.

        Raises
        ------
        ValueError
            Invalid preset, source, controls, or incompatible checkpoint.
        FileExistsError
            A checkpoint exists and resume is disabled.
        """
        from .._benchmark import (
            _seed_metadata,
            _seeded,
            _seeds,
            _validate_output_saving,
        )
        from .._benchmark_logging import _capture, _Progress, _validate_logging
        from ..benchmark import _resolve_benchmark_config

        timeout_explicit = timeout is not _UNSET
        allow_remote_explicit = allow_remote_code is not _UNSET
        cfg = _resolve_benchmark_config(
            {
                "preset": preset,
                "seed": seed,
                "device": device,
                "dtype": dtype,
                "device_map": device_map,
                "allow_remote_code": allow_remote_code,
                "timeout": timeout,
                "verbose": verbose,
                "max_log_lines": max_log_lines,
                "log_interval": log_interval,
                "save_outputs": save_outputs,
                "save_logs": save_logs,
                "log_timezone": log_timezone,
                "log_color": log_color,
                "cache": cache,
                "cache_dir": cache_dir,
                "mode": mode,
                "stream": stream,
                "packed": packed,
            },
            default_preset=None,
            unset=_UNSET,
        )
        preset = cfg["preset"]
        seed = cfg["seed"]
        device = cfg["device"]
        dtype = cfg["dtype"]
        device_map = cfg["device_map"]
        allow_remote_code = cfg["allow_remote_code"]
        timeout = cfg["timeout"]
        verbose = cfg["verbose"]
        max_log_lines = cfg["max_log_lines"]
        log_interval = cfg["log_interval"]
        save_outputs = cfg["save_outputs"]
        save_logs = cfg["save_logs"]
        log_timezone = cfg["log_timezone"]
        log_color = cfg["log_color"]
        cache = cfg["cache"]
        cache_dir = cfg["cache_dir"]

        _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
        _validate_output_saving(save_outputs, preset, modules, save)
        validators.validate_type(save_logs, bool, "save_logs")
        validators.validate_type(cache, bool, "cache")
        compat_flags = {}
        if preset == "compatibility":
            compat_flags = {
                "mode": list(select_modes(cfg["mode"])),
                "stream": cfg["stream"],
                "packed": cfg["packed"],
            }
            for flag_name in ("stream", "packed"):
                validators.validate_type(compat_flags[flag_name], bool, flag_name)
            rep_stream = None
        else:
            if mode is not _UNSET or packed is not _UNSET:
                raise ValueError("mode and packed coverage require preset='compatibility'")
            rep_stream = None if stream is _UNSET else stream
        _seeds(seed)
        performance_controls = (target, batch, workers, prefetch, rep_stream, paths)
        if preset != "representative" and any(
            value is not None for value in performance_controls
        ):
            raise ValueError(
                "batch/workers/prefetch/stream/target/paths require preset='representative'"
            )
        if isinstance(seed, (list, tuple)) or any(
            value is not None for value in (device, dtype, device_map)
        ):
            from ..benchmark import benchmark

            if (
                type(self) is Detector
                or self.class_name.startswith("__main__.")
                or "<locals>" in self.class_name
            ):
                raise ValueError(
                    "Runtime sweeps require a reloadable wrapper class in an importable module"
                )
            metadata, prompts = self._resolve_prediction(prompt, kwargs, validate=False)
            metadata["class"] = self.class_name
            metadata["model_id"] = self.model_id
            return benchmark(
                metadata,
                source=source,
                preset=preset,
                video_source=video_source,
                modules=modules,
                seed=seed,
                save=save,
                resume=resume,
                verbose=verbose,
                max_log_lines=max_log_lines,
                log_interval=log_interval,
                save_outputs=save_outputs,
                save_logs=save_logs,
                log_timezone=log_timezone,
                log_color=log_color,
                cache=cache,
                cache_dir=cache_dir,
                device=device,
                dtype=dtype,
                device_map=device_map,
                timeout=timeout,
                allow_remote_code=allow_remote_code,
                iterations=iterations,
                warmup=warmup,
                prompt=prompts,
                **(
                    {
                        "target": target,
                        "batch": batch,
                        "workers": workers,
                        "prefetch": prefetch,
                        "stream": rep_stream,
                        "paths": paths,
                    }
                    if preset == "representative"
                    else (compat_flags if preset == "compatibility" else {})
                ),
            )
        if (timeout_explicit and timeout != 600) or (
            allow_remote_explicit and allow_remote_code
        ):
            raise ValueError("timeout and allow_remote_code require runtime choices")
        if preset == "representative":
            from .._benchmark_performance import representative

            return representative(
                self,
                source,
                target=target,
                prompt=(
                    self.predict_config.get("prompt") if prompt is _UNSET else prompt
                ),
                iterations=iterations,
                warmup=warmup,
                batch=1 if batch is None else batch,
                workers=1 if workers is None else workers,
                prefetch=1 if prefetch is None else prefetch,
                stream=(False, True) if rep_stream is None else rep_stream,
                paths=paths,
                modules=modules,
                video_source=video_source,
                seed=seed,
                save=save,
                resume=resume,
                verbose=verbose,
                max_log_lines=max_log_lines,
                log_interval=log_interval,
                save_outputs=save_outputs,
                save_logs=save_logs,
                log_timezone=log_timezone,
                options=kwargs,
            )
        if preset is not None:
            from .._benchmark import compatibility

            options = dict(kwargs)
            if prompt is not _UNSET:
                options["prompt"] = prompt
            return compatibility(
                self,
                source,
                video_source=video_source,
                modules=modules,
                seed=seed,
                save=save,
                resume=resume,
                verbose=verbose,
                preset=preset,
                iterations=iterations,
                warmup=warmup,
                options=options,
                **compat_flags,
                max_log_lines=max_log_lines,
                log_interval=log_interval,
                save_outputs=save_outputs,
                save_logs=save_logs,
                log_timezone=log_timezone,
                log_color=log_color,
                cache=cache,
                cache_dir=cache_dir,
                timeout=timeout,
            )
        if (
            video_source is not None
            or modules is not None
            or save is not None
            or resume
        ):
            raise ValueError("Suite controls require preset='compatibility'")
        iterations = 20 if iterations is None else iterations
        warmup = 5 if warmup is None else warmup
        validators.validate_count(iterations, "iterations")
        validators.validate_count(warmup, "warmup", minimum=0)
        if any(
            key in kwargs
            for key in (
                "stream",
                "batch",
                "workers",
                "prefetch",
                "vid_stride",
                "max_frames",
            )
        ):
            raise ValueError(
                "benchmark accepts inference options, not stream or sampling controls"
            )

        img = source if source is not None else PIL.Image.new("RGB", (640, 640))
        if hasattr(img, "__next__") or getattr(img, "is_stream", False):
            raise ValueError(
                "Materialize a finite benchmark source before calling benchmark"
            )

        metadata, prompts = self._resolve_prediction(prompt, kwargs)
        images, _ = utils.resolve_images(img, stream=False)
        if not images:
            raise ValueError("benchmark source must contain at least one image")
        runtime_backend, synchronize = utils._benchmark_runtime(self.model)
        latencies = []
        with (
            _Progress(
                verbose,
                max_log_lines,
                log_interval,
                log_timezone=log_timezone,
                log_color=log_color,
            ) as progress,
            self._isolated_prediction_state(),
            _seeded(seed),
            _capture(progress),
        ):
            progress.update(f"RUNNING latency {self.model_id} seed={seed}")
            for sample in range(warmup + iterations):
                synchronize()
                start = time.perf_counter() if sample >= warmup else None
                try:
                    self._infer_batch(images, prompts, metadata)
                finally:
                    synchronize()
                if start is not None:
                    latencies.append(time.perf_counter() - start)
                    progress.update(
                        f"iteration {sample - warmup + 1}/{iterations}: {latencies[-1] * 1000:.2f} ms"
                    )
                else:
                    progress.update(f"warmup {sample + 1}/{warmup}")
            progress.update(f"COMPLETED latency {self.model_id} seed={seed}")

        average = statistics.mean(latencies)
        report = {
            "model_id": self.model_id,
            "backend": self.backend,
            "runtime_backend": runtime_backend,
            "image_size": f"{images[0].width}x{images[0].height}",
            "iterations": iterations,
            "seed": seed,
            **_seed_metadata(),
            "warmup": warmup,
            "latency_avg_ms": round(average * 1000, 2),
            "latency_median_ms": round(statistics.median(latencies) * 1000, 2),
            "latency_p95_ms": round(
                sorted(latencies)[math.ceil(0.95 * iterations) - 1] * 1000, 2
            ),
            "fps": round(len(images) / average, 1) if average else 0.0,
            "images_per_iteration": len(images),
            "measurement_scope": "completed prepared-input pipeline per iteration; media resolution excluded",
            "load_options": {
                key: utils.clone_value(metadata.get("model", {}).get(key))
                for key in ("device", "dtype", "device_map")
            },
            "throughput_unit": "images/second",
            "predict_config": self._config_snapshot(metadata, prompts),
        }
        return report

    def help(self) -> Dict[str, Any]:
        """Return standardized usage guide and custom parameters for the model."""
        guide: Dict[str, Any] = {
            "model_id": self.model_id,
            "methods": {
                "predict(source, prompt, ...)": "Perform detection on images, videos, directories, or streams.",
                "benchmark(iterations=20, warmup=5)": "Evaluate inference latency (ms) and throughput (FPS).",
                "info()": "Return architecture, backend, state, and active settings as a dictionary.",
            },
        }
        settings_dict = self.settings
        if isinstance(settings_dict, dict):
            custom = {
                f"{g}.{k}": v
                for g, val in settings_dict.items()
                if isinstance(val, dict)
                for k, v in val.items()
            }
            if custom:
                guide["custom_parameters"] = custom
        return guide

    # =========================================================================
    # 3. INTERNAL STATE & BATCH INFERENCE HELPERS
    # =========================================================================

    @contextmanager
    def _prediction_session(self, options):
        """Prepare a prediction once and release resources when iteration ends.

        Subclasses may override this private hook and yield an inference callable.
        The default requires only ``forward`` and allocates no session state.
        """
        yield self.forward

    def _infer_batch(
        self,
        images: Sequence[Any],
        prompt: Any,
        metadata: Dict[str, Any],
        offset: int = 0,
        frame_step: int = 1,
        prepared_images: Optional[Sequence[Any]] = None,
        batch_records: Optional[Sequence[Any]] = None,
        prediction_snapshot: Optional[Dict[str, Any]] = None,
        inference: Any = None,
        vocabulary: Optional[Dict[int, str]] = None,
        native: bool = False,
    ) -> Any:
        with (
            self._use_metadata(metadata),
            (
                nullcontext(inference)
                if inference is not None
                else self._prediction_session(metadata)
            ) as infer,
        ):
            if vocabulary is None:
                vocabulary = self._session_prompt(prompt)
            names = vocabulary
            start = time.perf_counter()
            prepared = (
                prepared_images
                if prepared_images is not None
                else _materialize_model_images(images, input_format=self._input_config.get("color", "bgr"))
            )
            if len(prepared) != len(images):
                raise ValueError("prepared image count must match source image count")
            if native:
                payload = infer(
                    images=prepared, prompt=utils.clone_value(prompt), native=True
                )
                return self._split_native_batch(payload, len(images))
            raw = list(infer(images=prepared, prompt=utils.clone_value(prompt)))
            elapsed = (time.perf_counter() - start) * 1000 / max(1, len(images))
            if len(raw) != len(images):
                raise ValueError(
                    "forward() must return exactly one result per input image"
                )

            frames = []
            lat_ms = round(elapsed, 2)
            fps_val = round(1000 / max(elapsed, 0.001), 1)
            pred_snapshot = (
                prediction_snapshot
                if prediction_snapshot is not None
                else self._config_snapshot(metadata, prompt)
            )
            records = batch_records if batch_records is not None else [None] * len(images)
            for index, (result, image, record) in enumerate(zip(raw, images, records)):
                validators.validate_type(result, (dict, Detection), "forward result")
                frame = self._pack_detection(
                    result,
                    image,
                    offset + index * frame_step,
                    lat_ms,
                    fps_val,
                    record=record,
                )
                self._bind_vocabulary(frame, names)
                self._annotate_frame(frame, metadata, prompt, pred_snapshot)
                frames.append(frame)
            return frames

    def _annotate_frame(self, frame, metadata, prompt, snapshot):
        config = _clone_flat(dict(metadata.get("post", {})))
        if frame.metadata:
            config.update(_clone_flat(frame.metadata))
        config.update(
            prompt=_clone_flat(prompt), predict_config=_clone_flat(snapshot),
            model_id=self.model_id, backend=self.backend, source_path=frame.source_path,
            frame_index=frame.frame_index, image_frame_index=frame.frame_index,
        )
        frame.metadata = config

    def _pack_detection(
        self,
        det: Any,
        image: Any,
        frame_index: int,
        lat_ms: float,
        fps_val: float,
        record: Any = None,
    ) -> Detection:
        """Normalise one raw result into a Detection in processed coordinates (no auto-restore)."""
        np, media, outputs, preprocessing = _runtime_modules()
        is_lazy = isinstance(image, media.LazyImage)
        img_path = (
            (str(image.path) if image.path is not None else image.url)
            if is_lazy
            else getattr(image, "path", getattr(image, "filename", None))
        )

        # Resolve per-execution trace, sizes, and processed/original sources.
        if record is not None:
            trace = tuple(dict(step) for step in record.trace)
            original_size = record.original_size
            processed_size = record.processed_size
            actual_idx = int(record.frame_index if record.frame_index is not None else record.position)
            processed_pixels = record.processed_pixels
        else:
            raw_trace = getattr(image, "_preprocessing_trace", None)
            trace = tuple(dict(step) for step in preprocessing.get_trace(image)) if raw_trace else ()
            original_size = getattr(image, "_preprocessing_original_size", None)
            processed_size = getattr(image, "size", None)
            rec_idx = getattr(image, "frame_index", None)
            actual_idx = int(frame_index if rec_idx is None else rec_idx)
            processed_pixels = None

        orig_source = image.original() if is_lazy else image
        if processed_pixels is not None:
            display_source = media.LazyImage(processed_pixels, frame_index=actual_idx)
            display_source._capture_id = getattr(image, "_capture_id", None)
            if img_path is not None:
                display_source._path = getattr(image, "path", None)
                display_source._url = str(img_path)
        else:
            display_source = image if is_lazy else (media.LazyImage(img_path) if img_path is not None else image)

        target_size = processed_size or getattr(display_source, "size", None)

        if isinstance(det, dict):
            b_list, s_list = det.get("boxes", []), det.get(
                "scores", [1.0] * len(det.get("boxes", []))
            )
            l_list, c_list = det.get("labels", ["object"] * len(b_list)), det.get(
                "class_ids", range(len(b_list))
            )
            det = outputs.build_detections(
                [display_source],
                [
                    {
                        "boxes": b_list,
                        "scores": s_list,
                        "labels": l_list,
                        "class_ids": c_list,
                    }
                ],
                names=self.names,
            )[0]
            det._frame_index = actual_idx
            det._identity = (det._source_id, actual_idx)
            if target_size is not None:
                det._image_size = target_size
        else:
            fresh_output = bool(det._fresh_output)
            det._fresh_output = False
            if det._owner is not None or not fresh_output:
                det = det._clone()
            det._source_path = (
                str(img_path) if img_path is not None else det._source_path
            )
            det._image_size = (
                target_size if target_size is not None else getattr(display_source, "size", None)
            )
            if det._source is not display_source:
                det._source = display_source
                det._source_id, _ = outputs._source(display_source, None)
            det._frame_index = actual_idx
            det._identity = (det._source_id, actual_idx)

        det._trace_history = trace
        det._restore_trace = list(trace) if trace else None
        det._is_restored = False
        det._processed_size = target_size
        det._original_size = (
            original_size
            if original_size is not None
            else (tuple(int(v) for v in trace[0]["before"]) if trace and "before" in trace[0] else target_size)
        )
        if is_lazy and (trace or getattr(image, "_preprocessing_ops", ()) or processed_pixels is not None):
            det._original_source = orig_source
        det._source_path = (
            str(getattr(orig_source, "path", None) or getattr(orig_source, "url", img_path))
            if (img_path or getattr(orig_source, "url", None))
            else None
        )
        det.metadata.update({"speed": {"inference": lat_ms, "fps": fps_val}})
        return det

    def _resolve_prediction(
        self,
        prompt: Any,
        kwargs: Dict[str, Any],
        *,
        validate: bool = True,
        runtime: bool = True,
    ) -> Any:
        base = utils.clone_value(dict(self._metadata))
        base.update(utils.clone_value(self.settings))
        saved = {k: v for k, v in self._predict_config.items() if k != "prompt"}
        base = utils.resolve_metadata(base, saved, runtime=True)
        resolved = utils.resolve_metadata(base, kwargs, runtime=runtime)
        effective_prompt = (
            utils.clone_value(self._predict_config["prompt"])
            if prompt is _UNSET
            else self._normalize_prediction_prompt(prompt)
        )
        if validate:
            self._validate_prediction(resolved, effective_prompt)
        return resolved, effective_prompt

    def _remember_prediction(self, metadata: Dict[str, Any], prompt: Any) -> None:
        base = utils.clone_value(dict(self._metadata))
        base.update(utils.clone_value(self.settings))
        defaults = utils.parameter_groups(base)
        remembered = {"prompt": utils.clone_value(prompt)}
        for group in utils.runtime_groups(metadata):
            changed = {
                k: utils.clone_value(v)
                for k, v in metadata[group].items()
                if not (k in defaults[group] and _values_match(v, defaults[group][k]))
            }
            if changed:
                remembered[group] = changed
        self._predict_config = remembered

    def _config_snapshot(self, metadata: Dict[str, Any], prompt: Any) -> Dict[str, Any]:
        groups = utils.parameter_groups(metadata)
        priority = utils.normalize_priority(groups, metadata.get("priority"))
        result = {"prompt": utils.clone_value(prompt)}
        for group, values in groups.items():
            for key, value in values.items():
                if group == "model" and key in _LOADING_OPTIONS:
                    continue
                name = key if key in priority.get(group, ()) else f"{group}_{key}"
                result[name] = utils.clone_value(value)
        return result

    def _normalize_prediction_prompt(self, prompt: Any) -> Any:
        hook = getattr(self, "prompt_hook", None)
        if hook is None:
            return TextPrompt(allow_none=True).normalize(prompt)
        if not getattr(hook, "class_labels", True):
            return hook(prompt)
        return hook.normalize(prompt)

    def _validate_prediction(self, metadata: Dict[str, Any], prompt: Any) -> None:
        for values in utils.parameter_groups(metadata).values():
            for name in ("threshold", "iou", "text_threshold"):
                if name in values:
                    value = values[name]
                    validators.validate_type(value, (int, float), name)
                    if (
                        isinstance(value, bool)
                        or not math.isfinite(value)
                        or not 0 <= value <= 1
                    ):
                        raise ValueError(
                            f"{name} must be a finite number between 0 and 1"
                        )
            for name in (
                "source",
                "verbose",
                "batch",
                "vid_stride",
                "max_frames",
                "native",
                "raw",
                "packed",
                "output_path",
                "mode",
                "stream",
                "sample_rate",
                "indexed",
                "prefetch",
                "workers",
            ):
                if name in values:
                    raise ValueError(
                        f"{name} is an execution control, not a persistent inference option"
                    )

    def _snapshot_prediction_state(self) -> Dict[str, Any]:
        state = {"names": dict(self.names)}
        if hasattr(getattr(self, "model", None), "names"):
            state["native_names"] = dict(self.model.names)
        return state

    def _restore_prediction_state(self, state: Dict[str, Any]) -> None:
        for name, value in state.items():
            if name != "native_names":
                setattr(self, name, copy(value))
        if "native_names" in state and hasattr(
            getattr(self, "model", None), "set_classes"
        ):
            native = state["native_names"]
            if dict(self.model.names) != native:
                self.model.set_classes(list(native.values()))

    @contextmanager
    def _isolated_prediction_state(self):
        state = self._snapshot_prediction_state()
        config = utils.clone_value(self._predict_config)
        try:
            yield
        finally:
            self._predict_config = config
            try:
                self._restore_prediction_state(state)
            except Exception as error:
                raise RuntimeError(
                    "Failed to restore backend inference state"
                ) from error

    def _session_prompt(self, prompt):
        """Resolve class IDs or text vocabulary once for an inference session."""
        hook = getattr(self, "prompt_hook", None)
        if hook is None or not getattr(hook, "class_labels", True):
            return dict(self.names)
        if isinstance(hook, ClassPrompt):
            hook(prompt, names=self.names)
            return dict(self.names)
        defaults = self.names
        if not defaults and "default_classes" in self.metadata.get("model", {}):
            defaults = dict(enumerate(self.metadata["model"]["default_classes"]))
        names, _ = hook.prepare(prompt, names=defaults)
        return names

    def _bind_vocabulary(self, frame: Detection, names: Dict[int, str]) -> None:
        """Validate declared IDs or allocate generated labels in logical input order."""
        hook = getattr(self, "prompt_hook", None)
        generated = (hook is None and not self.names) or not getattr(
            hook, "class_labels", True
        )
        ids = {label: cid for cid, label in names.items()}
        class_ids = []
        for cid, label in zip(frame.class_ids, frame.labels):
            if generated:
                if label not in ids:
                    cid = max(names, default=-1) + 1
                    names[cid] = label
                    ids[label] = cid
                cid = ids[label]
            elif names.get(cid) != label:
                raise ValueError(
                    f"Backend class ID/label {cid!r}/{label!r} is outside the effective vocabulary"
                )
            class_ids.append(cid)
        np = _runtime_modules()[0]
        frame._class_ids = np.asarray(class_ids, dtype=np.int32)
        frame._registry = dict(zip(class_ids, frame.labels))
        frame._label_ids = {label: cid for cid, label in frame._registry.items()}
        frame._boxes_cache = None

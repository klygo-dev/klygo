"""Public bounded-memory batching and prefetching for Klygo media."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
from threading import Event, Semaphore, Thread
from queue import Queue
import weakref
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image

from ._lazy_media import LazyImage
from ._pixels import _color, _convert, _from_pil, _pil, _tag, _validate_array

_NUMPY_COLORS = frozenset({"bgr", "rgb", "bgra", "rgba", "gray", "hsv", "lab", "hls"})
_PIL_COLORS = frozenset({"rgb", "rgba", "gray", "l"})


@dataclass(frozen=True)
class _BatchRecord:
    """Per-item execution metadata isolated from shared LazyImage proxies."""

    position: int
    frame_index: Optional[int]
    original_size: Optional[Tuple[int, int]]
    processed_size: Optional[Tuple[int, int]]
    trace: Tuple[Dict[str, Any], ...]
    processed_pixels: Optional[np.ndarray] = None


class MediaBatch:
    """One materialized media batch paired with its ordered source items."""

    __slots__ = ("data", "sources", "records")

    def __init__(
        self,
        data: Union[Tuple[Any, ...], np.ndarray],
        sources: Tuple[Any, ...],
        records: Tuple[_BatchRecord, ...],
    ) -> None:
        self.data = data
        self.sources = sources
        self.records = records

    def __len__(self) -> int:
        return len(self.sources)

    def __repr__(self) -> str:
        kind = f"ndarray{tuple(self.data.shape)}" if isinstance(self.data, np.ndarray) else f"tuple[{len(self.data)}]"
        return f"MediaBatch(len={len(self)}, data={kind})"


def _validate_non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be an integer >= 0")
    return value


def _validate_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1")
    return value


def _item_size(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, np.ndarray) and value.ndim >= 2:
        return (int(value.shape[1]), int(value.shape[0]))
    if isinstance(value, Image.Image):
        return (int(value.width), int(value.height))
    return None


def _compact_crop(array: np.ndarray) -> np.ndarray:
    """Detach a small crop that would otherwise retain a large decoded frame."""
    owner = array
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    if owner.nbytes > 2 * array.nbytes:
        return _tag(array.copy(order="C"), _color(array))
    return array


def _finalize_numpy(
    array: np.ndarray,
    *,
    color: Optional[str],
    contiguous: bool,
) -> np.ndarray:
    source_color = _color(array)
    if color is None or source_color == color.upper():
        arr = array if getattr(array, "_color_space", None) else _tag(array, source_color)
    else:
        arr = _convert(array, color, source_color)
    if contiguous and not arr.flags["C_CONTIGUOUS"]:
        arr_color = _color(arr)
        trace = getattr(arr, "_preprocessing_trace", None)
        arr = _tag(np.ascontiguousarray(arr), arr_color, trace=trace)
    return arr


def _prepare_one(
    source: Any,
    position: int,
    *,
    format: str,
    color: Optional[str],
    contiguous: bool,
    predecoded: Optional[np.ndarray] = None,
) -> Tuple[Any, _BatchRecord]:
    frame_index = getattr(source, "frame_index", None) if isinstance(source, LazyImage) else None
    try:
        if isinstance(source, LazyImage):
            if not source._instructions and not source._preprocessing_ops:
                arr = predecoded if predecoded is not None else source._load_array(cache=False)
                size = (int(arr.shape[1]), int(arr.shape[0]))
                if source._cached_size is None:
                    source._cached_size = size
                orig_size = source._preprocessing_original_size or size
                if format == "pil":
                    out = _pil(arr, color)
                else:
                    out = _finalize_numpy(arr, color=color, contiguous=contiguous)
                rec = _BatchRecord(
                    position=position,
                    frame_index=frame_index,
                    original_size=orig_size,
                    processed_size=size,
                    trace=(),
                    processed_pixels=None,
                )
                return out, rec

            orig_size = source._preprocessing_original_size
            if orig_size is None:
                if predecoded is not None:
                    orig_size = (int(predecoded.shape[1]), int(predecoded.shape[0]))
                else:
                    s = source.original().size
                    orig_size = s if s != (0, 0) else None

            # Execute on an isolated clone so duplicate proxies with random ops
            # never overwrite each other's trace or cached dimensions.
            proxy = LazyImage(source)
            if predecoded is not None:
                proxy._image = predecoded
            executed = proxy._execute_preprocessing(cache=False)
            trace = tuple(dict(step) for step in proxy._preprocessing_trace)
            if orig_size is None and trace and "before" in trace[0]:
                orig_size = tuple(int(v) for v in trace[0]["before"])
            proc_size = _item_size(executed)
            if isinstance(executed, Image.Image):
                arr = _from_pil(executed)
            else:
                arr = _compact_crop(_tag(executed, _color(executed)))

            if format == "pil":
                out = executed if (isinstance(executed, Image.Image) and color is None) else _pil(arr, color)
            else:
                out = _finalize_numpy(arr, color=color, contiguous=contiguous)

            rec = _BatchRecord(
                position=position,
                frame_index=frame_index,
                original_size=orig_size,
                processed_size=proc_size,
                trace=trace,
                processed_pixels=arr if isinstance(arr, np.ndarray) else None,
            )
            return out, rec

        if isinstance(source, Image.Image):
            arr = _from_pil(source)
            size = (int(source.width), int(source.height))
            if format == "pil":
                out = _pil(arr, color)
            else:
                out = _finalize_numpy(arr, color=color, contiguous=contiguous)
            return out, _BatchRecord(position, None, size, size, (), None)

        if isinstance(source, np.ndarray):
            _validate_array(source)
            arr = _tag(source, _color(source))
            size = (int(arr.shape[1]), int(arr.shape[0]))
            if format == "pil":
                out = _pil(arr, color)
            else:
                out = _finalize_numpy(arr, color=color, contiguous=contiguous)
            return out, _BatchRecord(position, None, size, size, (), None)

        raise TypeError(
            f"Unsupported batch item type {type(source).__name__}; expected LazyImage, numpy.ndarray, or PIL.Image.Image"
        )
    except Exception as exc:
        if hasattr(exc, "add_note"):
            exc.add_note(f"klygo.media.batches failed at position={position}, frame_index={frame_index}")
        raise


def _prepare_chunk(
    sources: Sequence[Any],
    positions: Sequence[int],
    predecoded: Sequence[Optional[np.ndarray]],
    *,
    format: str,
    color: Optional[str],
    contiguous: bool,
) -> List[Tuple[Any, _BatchRecord]]:
    return [
        _prepare_one(
            src,
            pos,
            format=format,
            color=color,
            contiguous=contiguous,
            predecoded=dec,
        )
        for src, pos, dec in zip(sources, positions, predecoded)
    ]


def _stack_items(items: List[np.ndarray]) -> np.ndarray:
    first = items[0]
    ref_shape = first.shape
    ref_dtype = first.dtype
    ref_color = _color(first)
    for idx, arr in enumerate(items[1:], start=1):
        if arr.shape != ref_shape:
            raise ValueError(
                f"Cannot stack batch: item {idx} has shape {arr.shape}, expected {ref_shape}"
            )
        if arr.dtype != ref_dtype:
            raise ValueError(
                f"Cannot stack batch: item {idx} has dtype {arr.dtype}, expected {ref_dtype}"
            )
        if _color(arr) != ref_color:
            raise ValueError(
                f"Cannot stack batch: item {idx} has color {_color(arr)}, expected {ref_color}"
            )
    stacked = np.empty((len(items),) + ref_shape, dtype=ref_dtype, order="C")
    for idx, arr in enumerate(items):
        stacked[idx] = arr
    return _tag(stacked, ref_color)


def _exact_item_count(frames: Any) -> Optional[int]:
    if getattr(frames, "is_stream", False):
        return None
    if (
        getattr(frames, "_predicates", None)
        or getattr(frames, "_motion_threshold", None) is not None
        or getattr(frames, "_deduplicate_threshold", None) is not None
    ):
        return None
    if isinstance(frames, Sequence):
        return len(frames)
    if hasattr(frames, "__len__"):
        try:
            return len(frames)
        except TypeError:
            return None
    return None


class MediaBatches:
    """Single-use bounded-memory batch iterator over media frames."""

    def __init__(
        self,
        frames: Any,
        batch: int = 1,
        workers: int = 0,
        prefetch: int = 0,
        format: str = "numpy",
        color: Optional[str] = None,
        contiguous: bool = False,
        stack: bool = False,
        drop_last: bool = False,
    ) -> None:
        if isinstance(frames, (str, bytes, os.PathLike, int, bool)):
            raise TypeError(
                "frames must be a MediaFrames or iterable of images; open paths or captures with media.load()"
            )
        if not hasattr(frames, "__iter__"):
            raise TypeError("frames must be an iterable of images")

        self.batch = _validate_positive_int(batch, "batch")
        self.workers = _validate_non_negative_int(workers, "workers")
        self.prefetch = _validate_non_negative_int(prefetch, "prefetch")

        if not isinstance(format, str):
            raise TypeError("format must be a string ('numpy' or 'pil')")
        fmt = format.lower()
        if fmt not in ("numpy", "pil"):
            raise ValueError("format must be 'numpy' or 'pil'")
        self.format = fmt

        if not isinstance(contiguous, bool):
            raise TypeError("contiguous must be a bool")
        if not isinstance(stack, bool):
            raise TypeError("stack must be a bool")
        if not isinstance(drop_last, bool):
            raise TypeError("drop_last must be a bool")

        if fmt == "pil":
            if stack:
                raise ValueError("stack=True is not supported with format='pil'")
            if contiguous:
                raise ValueError("contiguous=True is not supported with format='pil'")
            if color is not None:
                if not isinstance(color, str) or color.lower() not in _PIL_COLORS:
                    raise ValueError("PIL color must be 'rgb', 'rgba', 'gray', or None")
                color = color.lower()
        else:
            if color is not None:
                if not isinstance(color, str) or color.lower() not in _NUMPY_COLORS:
                    raise ValueError(
                        f"NumPy color must be one of {sorted(_NUMPY_COLORS)} or None"
                    )
                color = color.lower()

        self.color = color
        self.contiguous = contiguous
        self.stack = stack
        self.drop_last = drop_last

        self._frames = frames
        self._exact_items = _exact_item_count(frames)
        self._iterator: Optional[Iterator[Any]] = None
        self._started = False
        self._closed = False
        self._exhausted = False
        self._stopped = Event()
        self._position = 0

        self._producer: Optional[ThreadPoolExecutor] = None
        self._worker_pool: Optional[ThreadPoolExecutor] = None
        self._reader = None
        self._ready = None
        self._slots = None
        self._replenish = False
        self._pending: deque[Future[Any]] = deque()

    def __len__(self) -> int:
        if self._exact_items is None:
            raise TypeError("length is unavailable for streaming or filtered sources")
        if self.drop_last:
            return self._exact_items // self.batch
        return (self._exact_items + self.batch - 1) // self.batch

    def __iter__(self) -> "MediaBatches":
        return self

    def __enter__(self) -> "MediaBatches":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _start(self) -> None:
        if self._started:
            return
        self._started = True
        self._iterator = iter(self._frames)
        if self.workers > 1 and self.batch > 1:
            self._worker_pool = ThreadPoolExecutor(
                max_workers=self.workers, thread_name_prefix="klygo-batch-worker"
            )
        if self.prefetch > 0 and self.batch == 1:
            self._ready = Queue(self.prefetch + 1)
            self._slots = Semaphore(self.prefetch + 1)
            slots = self._slots
            self._reader = Thread(
                target=MediaBatches._read_singles,
                args=(weakref.ref(self, lambda _: slots.release()), slots, self._ready),
                name="klygo-batch-producer", daemon=True,
            )
            self._reader.start()
        elif self.prefetch > 0:
            self._producer = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="klygo-batch-producer"
            )
            for _ in range(self.prefetch + 1):
                self._pending.append(self._producer.submit(self._produce_one_batch))

    @staticmethod
    def _read_singles(owner, slots, ready) -> None:
        # Don't retain an abandoned iterator while waiting for a free slot.
        while True:
            slots.acquire()
            batches = owner()
            if batches is None or batches._stopped.is_set():
                return
            try:
                item = batches._single()
            except BaseException as exc:
                ready.put(exc)
                return
            finally:
                del batches
            ready.put(item)
            if item is None:
                return
            del item

    def _single(self) -> Optional[MediaBatch]:
        """Avoid per-chunk lists and worker scheduling for a single frame."""
        if self._stopped.is_set() or self._iterator is None:
            return None
        try:
            source = next(self._iterator)
        except StopIteration:
            return None
        position = self._position
        self._position += 1
        value, record = _prepare_one(
            source, position, format=self.format, color=self.color, contiguous=self.contiguous,
        )
        data = _stack_items([value]) if self.stack else (value,)
        return MediaBatch(data, (source,), (record,))

    def _pull_source_part(self) -> Optional[Tuple[List[Any], List[int], List[Optional[np.ndarray]]]]:
        if self._stopped.is_set() or self._iterator is None:
            return None
        sources: List[Any] = []
        positions: List[int] = []
        predecoded: List[Optional[np.ndarray]] = []
        for _ in range(self.batch):
            if self._stopped.is_set():
                return None
            try:
                item = next(self._iterator)
            except StopIteration:
                break
            pos = self._position
            self._position += 1
            decoded: Optional[np.ndarray] = None
            if isinstance(item, LazyImage) and (
                item._is_video_frame or item._capture_pixels is not None
            ):
                # Read shared video/capture frames sequentially on the producer thread
                # and hold a strong pixel reference before iterator lookahead unloads it.
                decoded = item._load_array(cache=False)
            sources.append(item)
            positions.append(pos)
            predecoded.append(decoded)
        if not sources:
            return None
        if self.drop_last and len(sources) < self.batch:
            return None
        return sources, positions, predecoded

    def _can_direct_bgr(self, source: Any, decoded: Optional[np.ndarray]) -> bool:
        if decoded is None or self.format != "numpy":
            return False
        if self.color not in (None, "bgr"):
            return False
        if not isinstance(source, LazyImage):
            return False
        if source._instructions or source._preprocessing_ops:
            return False
        if _color(decoded) != "BGR":
            return False
        if self.contiguous and not decoded.flags["C_CONTIGUOUS"]:
            return False
        return True

    def _build_batch(
        self,
        sources: List[Any],
        items: List[Any],
        records: List[_BatchRecord],
    ) -> MediaBatch:
        if self.stack:
            data: Union[Tuple[Any, ...], np.ndarray] = _stack_items(items)
        else:
            data = tuple(items)
        return MediaBatch(data=data, sources=tuple(sources), records=tuple(records))

    def _prepare_part_sync(
        self,
        sources: List[Any],
        positions: List[int],
        predecoded: List[Optional[np.ndarray]],
    ) -> MediaBatch:
        items: List[Any] = []
        records: List[_BatchRecord] = []
        for src, pos, dec in zip(sources, positions, predecoded):
            if self._can_direct_bgr(src, dec):
                size = (int(dec.shape[1]), int(dec.shape[0]))
                items.append(dec)
                records.append(_BatchRecord(pos, src.frame_index, size, size, (), None))
            else:
                out, rec = _prepare_one(
                    src,
                    pos,
                    format=self.format,
                    color=self.color,
                    contiguous=self.contiguous,
                    predecoded=dec,
                )
                items.append(out)
                records.append(rec)
        return self._build_batch(sources, items, records)

    def _submit_part_chunks(
        self,
        sources: List[Any],
        positions: List[int],
        predecoded: List[Optional[np.ndarray]],
    ) -> Optional[List[Future[List[Tuple[Any, _BatchRecord]]]]]:
        n = len(sources)
        if self._worker_pool is None or n <= 1 or self.workers <= 1:
            return None

        if all(self._can_direct_bgr(s, d) for s, d in zip(sources, predecoded)):
            return None
        num_chunks = min(self.workers, n)
        chunk_size = (n + num_chunks - 1) // num_chunks
        futures: List[Future[List[Tuple[Any, _BatchRecord]]]] = []
        for start in range(0, n, chunk_size):
            if self._stopped.is_set():
                return None
            end = min(start + chunk_size, n)
            futures.append(
                self._worker_pool.submit(
                    _prepare_chunk,
                    sources[start:end],
                    positions[start:end],
                    predecoded[start:end],
                    format=self.format,
                    color=self.color,
                    contiguous=self.contiguous,
                )
            )
        return futures

    def _produce_one_batch(self) -> Optional[Tuple[List[Any], Any, bool]]:
        pulled = self._pull_source_part()
        if pulled is None:
            return None
        sources, positions, predecoded = pulled
        chunk_futures = self._submit_part_chunks(sources, positions, predecoded)
        if chunk_futures is None:
            if self._stopped.is_set():
                return None
            return sources, self._prepare_part_sync(sources, positions, predecoded), True
        return sources, chunk_futures, False

    def __next__(self) -> MediaBatch:
        if self._closed or self._exhausted:
            raise StopIteration
        if not self._started:
            self._start()

        try:
            if self.batch == 1:
                if self._ready is None:
                    single = self._single()
                else:
                    if self._replenish:
                        self._slots.release()
                    self._replenish = True
                    single = self._ready.get()
                    if isinstance(single, BaseException):
                        raise single
                if single is None:
                    self._exhausted = True
                    self.close()
                    raise StopIteration
                return single
            if self._producer is None:
                pulled = self._pull_source_part()
                if pulled is None:
                    self._exhausted = True
                    self.close()
                    raise StopIteration
                sources, positions, predecoded = pulled
                chunk_futures = self._submit_part_chunks(sources, positions, predecoded)
                if chunk_futures is None:
                    return self._prepare_part_sync(sources, positions, predecoded)
                items: List[Any] = []
                records: List[_BatchRecord] = []
                for future in chunk_futures:
                    for item, rec in future.result():
                        items.append(item)
                        records.append(rec)
                return self._build_batch(sources, items, records)

            if not self._pending:
                self._exhausted = True
                self.close()
                raise StopIteration

            # Replenish on the next request, after the consumer releases
            # the previous turn. At most prefetch groups may read ahead.
            if len(self._pending) == self.prefetch:
                self._pending.append(self._producer.submit(self._produce_one_batch))
            submitted = self._pending.popleft().result()
            if submitted is None:
                self._exhausted = True
                self.close()
                raise StopIteration

            sources, payload, is_ready = submitted
            if is_ready:
                batch_obj = payload
            else:
                items = []
                records = []
                for future in payload:
                    for item, rec in future.result():
                        items.append(item)
                        records.append(rec)
                batch_obj = self._build_batch(sources, items, records)

            return batch_obj
        except StopIteration:
            raise
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Stop reading, cancel pending work, and release internal executors."""
        if self._closed:
            return
        self._closed = True
        self._stopped.set()
        reader, self._reader = self._reader, None
        if reader is not None:
            cancel = getattr(self._frames, "_cancel_capture", None)
            if cancel is not None:
                cancel()
            self._slots.release()
            reader.join()
            self._ready = None
        while self._pending:
            future = self._pending.popleft()
            future.cancel()
        producer, self._producer = self._producer, None
        worker_pool, self._worker_pool = self._worker_pool, None
        if producer is not None:
            cancel = getattr(self._frames, "_cancel_capture", None)
            if cancel is not None:
                cancel()
            producer.shutdown(wait=True, cancel_futures=True)
        if worker_pool is not None:
            worker_pool.shutdown(wait=True, cancel_futures=True)
        iterator, self._iterator = self._iterator, None
        # Only close internal iterators created by iter(frames), never close the
        # borrowed MediaFrames container itself.
        if iterator is not None and iterator is not self._frames:
            close_fn = getattr(iterator, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass


def batches(
    frames: Any,
    batch: int = 1,
    workers: int = 0,
    prefetch: int = 0,
    format: str = "numpy",
    color: Optional[str] = None,
    contiguous: bool = False,
    stack: bool = False,
    drop_last: bool = False,
) -> MediaBatches:
    """Iterate decoded and preprocessed media batches with bounded read-ahead.

    Parameters
    ----------
    frames : MediaFrames or iterable of LazyImage, numpy.ndarray, PIL.Image.Image
        Media container or image iterable. Open paths or captures with ``media.load()``.
    batch : int, default=1
        Number of images per batch.
    workers : int, default=0
        Number of worker threads for decoding and preprocessing (0 disables pool).
    prefetch : int, default=0
        Maximum number of batches prepared ahead of the consumer (0 disables prefetch).
    format : {'numpy', 'pil'}, default='numpy'
        Output pixel container format.
    color : str or None, default=None
        Target color space, or ``None`` to preserve the post-preprocessing color.
    contiguous : bool, default=False
        Ensure C-contiguous NumPy arrays (not supported with ``format='pil'``).
    stack : bool, default=False
        Stack homogeneous NumPy batch items into a single ``(B, ...)`` array.
    drop_last : bool, default=False
        Drop the final partial batch when fewer than ``batch`` items remain.

    Returns
    -------
    MediaBatches
        Single-use context-managed batch iterator yielding :class:`MediaBatch`.
    """
    return MediaBatches(
        frames,
        batch=batch,
        workers=workers,
        prefetch=prefetch,
        format=format,
        color=color,
        contiguous=contiguous,
        stack=stack,
        drop_last=drop_last,
    )

"""Shared structured logging, live rendering, and output capture."""

import math
import re
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone, tzinfo

from klygo import files, validators

_CAPTURE_TARGET = ContextVar("klygo_capture_target", default=None)
_CAPTURE_LOCK = threading.Lock()
_CAPTURE_USERS = 0
_CAPTURE_ROUTERS = None
_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")


class _StreamRouter:
    """Route only the current context's writes; unrelated threads keep stdout."""

    def __init__(self, fallback):
        self.fallback = fallback

    def write(self, text):
        target = _CAPTURE_TARGET.get()
        return (self.fallback if target is None else target).write(text)

    def flush(self):
        target = _CAPTURE_TARGET.get()
        return (self.fallback if target is None else target).flush()

    def __getattr__(self, name):
        return getattr(self.fallback, name)


def _console_output(stream):
    # Progress rendering must not feed its own captured output back into itself.
    while isinstance(stream, _StreamRouter):
        stream = stream.fallback
    return stream


def _resolve_timezone(log_timezone=None):
    """Resolve None (local system time), an hour offset, or tzinfo into a tzinfo."""
    if log_timezone is None:
        return None
    if isinstance(log_timezone, tzinfo):
        return log_timezone
    if isinstance(log_timezone, bool) or not isinstance(log_timezone, (int, float)):
        raise TypeError("log_timezone must be a numeric UTC hour offset or tzinfo")
    if not math.isfinite(log_timezone) or not -24 < log_timezone < 24:
        raise ValueError("log_timezone offset must be strictly between -24 and 24 hours")
    return timezone(timedelta(hours=float(log_timezone)))


def _validate_logging(max_log_lines, log_interval, log_timezone=None, log_color=False):
    validators.validate_count(max_log_lines, "max_log_lines")
    validators.validate_type(log_interval, (int, float), "log_interval")
    if (
        isinstance(log_interval, bool)
        or not math.isfinite(log_interval)
        or log_interval <= 0
    ):
        raise ValueError("log_interval must be a finite positive number of seconds")
    _resolve_timezone(log_timezone)
    validators.validate_type(log_color, bool, "log_color")


_sink = ContextVar("benchmark_progress_sink", default=None)

_TAG_ANSI = {
    "JOB": "\x1b[36m",
    "LOAD": "\x1b[34m",
    "RUN": "\x1b[36m",
    "PASS": "\x1b[32m",
    "UNSP": "\x1b[33m",
    "EXP": "\x1b[32m",
    "SKIP": "\x1b[33m",
    "DL": "\x1b[34m",
    "PROG": "\x1b[36m",
    "VRAM": "\x1b[36m",
    "ENV": "\x1b[36m",
    "INIT": "\x1b[36m",
    "INST": "\x1b[34m",
    "POST": "\x1b[34m",
    "CHK": "\x1b[36m",
    "USE": "\x1b[32m",
    "DEL": "\x1b[31m",
    "KEEP": "\x1b[32m",
    "DONE": "\x1b[1;35m",
    "COMP": "\x1b[1;35m",
    "SUM": "\x1b[1;35m",
    "FAIL": "\x1b[1;31m",
    "OOM": "\x1b[1;31m",
    "TIME": "\x1b[1;31m",
    "INT": "\x1b[1;31m",
    "WARN": "\x1b[1;33m",
}


def _colorize_line(line):
    match = re.match(r"^(\[\d{2}:\d{2}:\d{2}\])\s+([A-Z]+)(\s+.*)$", line)
    if not match:
        return line
    stamp, tag, rest = match[1], match[2], match[3]
    code = _TAG_ANSI.get(tag)
    if not code:
        return line
    return f"{line[:match.start(2)]}{code}{tag}\x1b[0m{rest}"


def _format_event(stamp, tag, column, description, width):
    return f"[{stamp}] {tag:<4}  {column:>{width}}  {description}"


def redact_text(text):
    text = re.sub(r"(?i)\b((?:https?|rtsp|rtmp|ftp)://)[^/\s@]+@", r"\1***:***@", text)
    text = re.sub(r"(?i)(\b(?:https?|rtsp|rtmp|ftp)://[^\s?#]+)[?#][^\s]*", r"\1?***", text)
    return re.sub(
        r"(?i)(\b[\w-]*(?:token|secret|password|passwd|api[_-]?key|authorization|credential)[\w-]*\s*[=:]\s*)(?:Bearer\s+)?[^\s&,]+",
        r"\1***", text,
    )


@contextmanager
def _event_sink(callback):
    token = _sink.set(callback)
    try:
        yield
    finally:
        _sink.reset(token)


class _LogSession:
    """Plain aligned status lines with bounded history and optional file logging."""

    def __init__(
        self,
        enabled,
        max_log_lines=25,
        log_interval=1,
        log_path=None,
        log_timezone=None,
        log_color=False,
        timeout=600,
        *,
        defer_log=False,
    ):
        _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
        self.enabled, self.log_interval, self.log_color = (
            enabled,
            log_interval,
            log_color,
        )
        self.time_width = max(5, len(f"{float(timeout):.2f}s"))
        self.tz = _resolve_timezone(log_timezone)
        self.lines = deque(maxlen=max_log_lines)
        self.started = time.monotonic()
        self._operations = {}
        self.output, self.sink = _console_output(sys.stdout), _sink.get()
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.handle = self.thread = self._log_file = None
        self._rendered = None
        self._closed = False
        self._status_width = 0
        self._mode = "silent"
        self._deferred_log = (
            tempfile.SpooledTemporaryFile(max_size=256 * 1024, mode="w+t", encoding="utf-8")
            if defer_log else None
        )
        if log_path is not None:
            self.open_log(log_path)
        if enabled:
            self._mode = self._stream_mode()
            try:
                from IPython import get_ipython
                from IPython.display import DisplayHandle, Pretty

                shell = get_ipython()
                if (
                    getattr(shell, "kernel", None) is not None
                    and callable(getattr(getattr(shell, "display_pub", None), "publish", None))
                ):
                    handle = DisplayHandle()
                    handle.display(Pretty(""))
                    self.handle, self._pretty = handle, Pretty
                    self._mode = "notebook"
            except ImportError:
                pass
            except Exception as error:
                self._diagnostic(f"notebook display initialization failed: {error}")
        if self.enabled or log_path is not None or defer_log:
            self.thread = threading.Thread(target=self._heartbeat, daemon=True)
            self.thread.start()

    def _stream_mode(self):
        try:
            return "terminal" if self.output.isatty() else "plain"
        except Exception:
            return "plain"

    @staticmethod
    def _diagnostic(message):
        try:
            stream = _console_output(sys.stderr)
            stream.write(f"Klygo logging: {message}\n")
            stream.flush()
        except Exception:
            pass

    def open_log(self, path):
        with self.lock:
            deferred, self._deferred_log = self._deferred_log, None
            try:
                resolved = files.path(path)
                files.mkdir(files.parent(resolved))
                self._log_file = open(resolved, "a", encoding="utf-8", errors="backslashreplace")
            except OSError as error:
                self._diagnostic(f"could not open log file: {error}")
            if deferred is not None:
                with deferred:
                    deferred.seek(0)
                    for entry in deferred:
                        self._file_entry(entry.rstrip("\n"))

    def _file_entry(self, entry):
        if self._deferred_log is not None:
            self._deferred_log.write(entry + "\n")
        if self._log_file is None:
            return
        try:
            self._log_file.write(entry + "\n")
            self._log_file.flush()
        except (OSError, ValueError) as error:
            self._diagnostic(f"could not write log: {error}")
            self._close_file()

    def _close_file(self):
        log_file, self._log_file = self._log_file, None
        if log_file is not None:
            try:
                log_file.close()
            except (OSError, ValueError) as error:
                self._diagnostic(f"could not close log: {error}")

    def _stream_write(self, text):
        while self._mode in {"terminal", "plain", "notebook"}:
            written = False
            try:
                try:
                    self.output.write(text)
                except UnicodeEncodeError as error:
                    safe = text.encode(error.encoding, "backslashreplace").decode(error.encoding)
                    self.output.write(safe)
                written = True
                self.output.flush()
                return True
            except Exception as error:
                mode = self._mode
                self._mode = "plain" if mode == "terminal" else "silent"
                self._diagnostic(f"{mode} output failed: {error}")
                if self._mode == "plain" and not written:
                    text = _ANSI.sub("", text).replace("\r", "").strip()
                    if not text:
                        return False
                    text += "\n"
                else:
                    return False
        return False

    def _emit(self, entry):
        self._file_entry(entry)
        if self._mode == "terminal":
            prefix = "\r" + " " * self._status_width + "\r" if self._status_width else ""
            self._status_width = 0
            color = _colorize_line(entry) if self.log_color else entry
            self._stream_write(prefix + color + "\n")
        elif self._mode == "plain":
            self._stream_write((_colorize_line(entry) if self.log_color else entry) + "\n")

    def __enter__(self):
        return self

    def __exit__(self, error_type, error, traceback):
        try:
            if error_type is not None:
                self.event("WARN", f"{error_type.__name__}: {error}")
        finally:
            self.close()

    def _stamp(self):
        return datetime.now(self.tz).strftime("%H:%M:%S")

    @staticmethod
    def _format_duration(seconds):
        total = max(0, int(seconds))
        mins, secs = divmod(total, 60)
        hours, mins = divmod(mins, 60)
        if hours:
            return f"{hours:02d}h{mins:02d}m{secs:02d}s"
        return f"{mins:02d}m{secs:02d}s"

    def _flush_pending_bar(self):
        pass

    def _heartbeat(self):
        while not self.stop.wait(self.log_interval):
            with self.lock:
                self._render()

    def event(self, tag, description, *, seconds=None, progress=None, scope=None):
        """Write a structured event and return the plain persisted line."""
        description = redact_text(_ANSI.sub("", str(description))).strip()
        if not description:
            return None
        description = " ".join(description.splitlines()).rstrip(".")
        column = progress if progress is not None else (f"{seconds:.2f}" if seconds is not None else "-")
        with self.lock:
            entry = _format_event(self._stamp(), tag, column, description, self.time_width)
            if not self._closed:
                if scope is not None:
                    if tag in {"DONE", "USE", "WARN"}:
                        self._operations.pop(scope, None)
                    elif self._operations.get(scope, (None,))[0] != tag:
                        self._operations[scope] = (tag, time.monotonic())
                self._flush_pending_bar()
                self.lines.append(entry[:2048])
                self._emit(entry)
            return entry

    def _header(self):
        elapsed = self._format_duration(time.monotonic() - self.started)
        active = " | ".join(
            f"{tag} {name} ({int(time.monotonic() - started)}s)"
            for name, (tag, started) in self._operations.items()
        )
        return f"Elapsed: {elapsed} | {active}" if active else f"Elapsed: {elapsed}"

    def _render(self):
        if self._mode not in {"notebook", "terminal"} or not self.lines:
            return
        header = self._header()
        if self._mode == "notebook":
            body = [_colorize_line(line) for line in self.lines] if self.log_color else self.lines
            snapshot = "\n".join([header, *body])
            if snapshot == self._rendered:
                return
            try:
                self.handle.update(self._pretty(snapshot))
            except Exception as error:
                self._diagnostic(f"notebook display update failed: {error}")
                self.handle = None
                self._mode = self._stream_mode()
                for entry in self.lines:
                    if not self._stream_write(entry + "\n"):
                        break
            else:
                self._rendered = snapshot
        elif header != self._rendered or not self._status_width:
            header = header[:200]
            if self._stream_write("\r" + header.ljust(self._status_width)):
                self._status_width = len(header)
                self._rendered = header

    def close(self):
        with self.lock:
            if self._closed:
                return
            self._closed = True
            self.stop.set()
        try:
            if self.thread is not None:
                self.thread.join(timeout=2)
            with self.lock:
                try:
                    self._flush_pending_bar()
                    self._render()
                    if self._mode == "terminal" and self._status_width:
                        self._stream_write("\n")
                finally:
                    self.handle = None
        finally:
            with self.lock:
                self._close_file()
                if self._deferred_log is not None:
                    self._deferred_log.close()
                    self._deferred_log = None


class _LogStream:
    """Coalesce backend writes; never retain unbounded text or save console logs."""

    def __init__(self, progress):
        # Avoid exposing `.progress` on sys.stdout/stderr; Ultralytics TQDM calls it if present.
        self._progress = progress
        self.pending = ""
        self.encoding = "utf-8"

    def write(self, text):
        # Coalesce carriage-return redraws and split before accumulation so logs stay bounded.
        length = len(text)
        text = text.replace("\r\n", "\n")
        for offset in range(0, len(text), 2048):
            chunk = text[offset : offset + 2048]
            pieces = (self.pending + chunk).split("\n")
            for line in pieces[:-1]:
                cleaned = line.rsplit("\r", 1)[-1]
                if cleaned.strip():
                    self._progress.update(cleaned)
            self.pending = pieces[-1].rsplit("\r", 1)[-1]
            if len(self.pending) >= 2048:
                self._progress.update(self.pending[:2048])
                self.pending = self.pending[2048:]
        return length

    def flush(self):
        if self.pending.strip():
            self._progress.update(self.pending)
        self.pending = ""

    def isatty(self):
        return False


@contextmanager
def _capture(progress):
    global _CAPTURE_USERS, _CAPTURE_ROUTERS
    stream = _LogStream(progress)
    with _CAPTURE_LOCK:
        if _CAPTURE_USERS == 0:
            _CAPTURE_ROUTERS = (_StreamRouter(sys.stdout), _StreamRouter(sys.stderr))
            sys.stdout, sys.stderr = _CAPTURE_ROUTERS
        _CAPTURE_USERS += 1
    token = _CAPTURE_TARGET.set(stream)
    try:
        yield
    finally:
        _CAPTURE_TARGET.reset(token)
        try:
            stream.flush()
        finally:
            with _CAPTURE_LOCK:
                _CAPTURE_USERS -= 1
                if _CAPTURE_USERS == 0:
                    out, err = _CAPTURE_ROUTERS
                    if sys.stdout is out:
                        sys.stdout = out.fallback
                    if sys.stderr is err:
                        sys.stderr = err.fallback
                    _CAPTURE_ROUTERS = None

"""Benchmark progress state and worker message formatting."""

import ast
import re
import time

from klygo.utils._logging import (
    _ANSI, _LogSession, _capture, _event_sink, _sink, _validate_logging, redact_text,
)

_CASE_DESCRIPTIONS = {
    "loading/info": "verify model metadata, schema flags, and info() contract",
    "modes/raw_model_stream_off": "verify raw mode with backend model_stream=False",
    "modes/raw_model_stream_on": "verify raw mode with backend model_stream=True",
    "modes/native_model_stream_rejected": "verify non-raw mode rejects model_stream=True",
    "modes/raw_execution_locks": "verify raw mode rejects Klygo execution controls",
    "batching/incomplete_final_batch": "verify batching handles incomplete final batch",
    "outputs/images_16": "predict image batch into standard Detections frames",
    "outputs/video_32": "stream video frames into ordered Detections frames",
    "outputs/packed_parity": "compare packed=True vs materialized Detections parity",
    "outputs/empty_input": "return empty Detections without error on empty input",
    "sources/pil": "predict directly from a single PIL Image input",
    "sources/numpy": "predict directly from a NumPy RGB array input",
    "sources/path": "load and predict from an image file path",
    "sources/directory": "load and predict from an image directory",
    "sources/indexed": "predict from an indexed MediaFrames collection",
    "sources/lazy_stream": "predict from a lazy streaming MediaFrames collection",
    "batching/batch_2": "verify batched inference with batch=2",
    "scheduling/workers_2": "verify parallel decode with workers=2",
    "scheduling/prefetch_2": "verify background prefetch with prefetch=2",
    "sampling/stride_2": "verify video frame sampling with stride=2",
    "sampling/max_frames_5": "verify video truncation cap with max_frames=5",
    "prompts/baseline": "predict with the default/baseline prompt",
    "prompts/reuse": "reuse previously bound prompt without re-specifying",
    "prompts/clear": "verify prompt='' clears or rejects empty prompt cleanly",
    "prompts/vocabulary_transitions": "switch prompts across calls without vocabulary leakage",
    "preprocessing/resize_trace": "restore bounding boxes from traced preprocessing resize",
    "state/latency_isolation": "ensure detector.benchmark() preserves predict state",
    "state/locked_group": "reject prediction on a locked Detections group",
    "cleanup/early_stream_close": "release resources cleanly when closing a stream early",
    "device_map/auto": "place and run model across devices with device_map='auto'",
}

_STATUS_SHORT = {
    "EXPECTED_ERROR": "EXP",
    "UNSUPPORTED": "UNSP",
    "SKIPPED_ENVIRONMENT": "SKIP",
    "SKIPPED_NOT_FOUND": "SKIP",
    "SKIPPED_POLICY": "SKIP",
    "TIMEOUT": "TIME",
    "INTERRUPTED": "INT",
}

_ALL_OUTCOMES = {
    "PASS",
    "FAIL",
    "SKIP",
    "UNSUPPORTED",
    "EXPECTED_ERROR",
    "SKIPPED_ENVIRONMENT",
    "SKIPPED_NOT_FOUND",
    "SKIPPED_POLICY",
    "OOM",
    "TIMEOUT",
    "INTERRUPTED",
}


def _describe_case(subject):
    if subject in _CASE_DESCRIPTIONS:
        return _CASE_DESCRIPTIONS[subject]
    if re.match(r"^modes/r[01]n[01]s[01]p[01]$", subject):
        return (
            f"run mode raw={subject[7]}, native={subject[9]}, stream={subject[11]}, packed={subject[13]}"
        )
    if re.match(r"^modes/n[01]s[01]p[01]$", subject):
        return (
            f"run mode native={subject[7]}, stream={subject[9]}, packed={subject[11]}"
        )
    return ""


class _Progress(_LogSession):
    """Format benchmark worker messages and track running cases."""

    def __init__(self, *args, **kwargs):
        self.current_job = ""
        self.current_step = "Starting benchmark"
        self.current_case = ""
        self.step_started = self._bar_started = time.monotonic()
        self.job_counts = {"PASS": 0, "FAIL": 0}
        self._active_bar = self._pending_file_bar = None
        self._next_slow_warn = 60
        super().__init__(*args, **kwargs)

    def _header(self):
        if self._operations:
            return super()._header()
        elapsed = self._format_duration(time.monotonic() - self.started)
        step_s = int(max(0, time.monotonic() - self.step_started))
        job = f" | {self.current_job}" if self.current_job else ""
        counts = f" | PASS={self.job_counts['PASS']} FAIL={self.job_counts['FAIL']}" if self.current_job else ""
        return f"Elapsed: {elapsed}{job} | {self.current_step} ({step_s}s){counts}"

    def publish_summary(self, lines):
        with self.lock:
            if self._mode == "notebook" and len(lines) + 1 > self.lines.maxlen:
                self._stream_write("".join(self._aligned(line) + "\n" for line in lines))

    @staticmethod
    def _is_download_bar(line):
        if line.startswith(("Fetching ", "Loading checkpoint shards:")):
            return True
        if line.startswith("Downloading ") and (
            "%" in line or "it/s" in line or "B/s" in line
        ):
            return True
        return bool(re.search(r"\d+%[|\s\u2500-\u259f]", line))

    def _flush_pending_bar(self):
        if self._pending_file_bar is not None:
            self._emit(self._pending_file_bar)
        self._pending_file_bar = None
        self._active_bar = None

    def _track_state(self, line):
        counter = re.match(r"^\[(\d+)/(\d+)\]\s*(.+)$", line)
        if counter:
            idx, total, rest = int(counter[1]), int(counter[2]), counter[3]
            if rest.startswith("LOADING "):
                body = rest[len("LOADING ") :].strip()
                m = re.match(r"^(\S+)\s+seed=(\S+)\s+(\{.*\})$", body)
                if m:
                    model_name, seed_val = m[1], m[2]
                    try:
                        rt = ast.literal_eval(m[3])
                        dev_part = (
                            f"device_map={rt['device_map']!r}"
                            if rt.get("device") is None
                            and rt.get("device_map") is not None
                            else f"device={rt.get('device')!r}"
                        )
                        dt_part = f"dtype={rt.get('dtype')!r}"
                        self.current_job = f"JOB {idx}/{total}: {model_name} ({dev_part}, {dt_part}, seed={seed_val})"
                    except (SyntaxError, ValueError):
                        self.current_job = f"JOB {idx}/{total}: {model_name}"
                self.current_case = ""
                self.current_step = "LOADING"
                self.step_started = time.monotonic()
                self._next_slow_warn = 60
                return
            status = rest.split(maxsplit=1)[0]
            if status in _ALL_OUTCOMES:
                self.current_case = ""
                self.current_step = status
                self.step_started = time.monotonic()
                return
            line = rest
        if line.startswith("LOADING "):
            self.current_step = "LOADING"
            self.step_started = time.monotonic()
            self._next_slow_warn = 60
        elif line.startswith("RUNNING "):
            self.current_case = line[len("RUNNING ") :].strip()
            self.current_step = f"RUN {self.current_case}"
            self.step_started = time.monotonic()
            self._next_slow_warn = 60
        elif line.startswith("PROGRESS "):
            self.current_step = f"PROG {line[len('PROGRESS '):].strip()}"
            self.step_started = time.monotonic()
        elif line.startswith(("SUM ", "COMPLETED ")):
            self.current_step = "DONE"
            self.step_started = time.monotonic()

    def _aligned(self, line):
        formatted = self._format_message(line)
        parts = formatted.split(maxsplit=2)
        if len(parts) >= 3:
            return formatted
        tag, column = parts
        description = {
            "LOAD": "Loading model", "RUN": "Running inference",
            "PROG": "Inference in progress", "COMP": "Benchmark completed",
            "SUM": "Benchmark summary", "DL": "Preparing benchmark inputs",
            "VRAM": "GPU memory sample",
        }.get(tag, "Benchmark event")
        return f"{tag:<4}  {column:>{self.time_width}}  {description}"

    def _format_message(self, line):
        w = self.time_width
        dash = f"{'-':>{w}}"
        counter = re.match(r"^\[(\d+)/(\d+)\]\s*", line)
        job_num = (
            f"{int(counter[1]):>2}/{int(counter[2]):<2}".strip() if counter else ""
        )
        if counter:
            line = line[counter.end() :]
        if line.startswith("COMPLETED {"):
            try:
                counts = ast.literal_eval(line[len("COMPLETED ") :])
                if isinstance(counts, dict):
                    summary = " | ".join(
                        f"{_STATUS_SHORT.get(k, k)}={v}" for k, v in counts.items()
                    )
                    tag = "DONE" if counter else "COMP"
                    return f"{tag:<5} {dash}  {summary or 'Benchmark completed'}"
            except (SyntaxError, ValueError):
                pass
        if not line:
            line = "Benchmark progress"
        parts = line.split(maxsplit=2)
        status = parts[0] if parts else "INFO"
        subject = parts[1] if len(parts) > 1 else ""
        rest = parts[2] if len(parts) > 2 else ""
        if counter and status == "LOADING":
            m = re.match(r"^seed=(\S+)\s+(\{.*\})$", rest)
            if m:
                try:
                    rt = ast.literal_eval(m[2])
                    dev_part = (
                        f"device_map={rt['device_map']!r}"
                        if rt.get("device") is None and rt.get("device_map") is not None
                        else f"device={rt.get('device')!r}"
                    )
                    dt_part = f"dtype={rt.get('dtype')!r}"
                    return f"JOB   {job_num:>{w}}  {subject} | {dev_part} | {dt_part} | seed={m[1]}"
                except (SyntaxError, ValueError):
                    pass
            return f"LOAD  {dash}  {subject} {rest}".rstrip()
        if status == "LOADING":
            return f"LOAD  {dash}  {subject} {rest}".rstrip()
        if status == "LOADED":
            dur = re.match(r"^\(([^)]+)\)\s*(.*)$", rest)
            if dur:
                return f"LOAD  {dur[1]:>{w}}  {subject} {dur[2]}".rstrip()
            return f"LOAD  {dash}  {subject} {rest}".rstrip()
        if status == "DL":
            dur = re.match(r"^\(([^)]+)\)$", subject)
            return (f"DL    {dur[1]:>{w}}  {rest}" if dur
                    else f"DL    {dash}  {subject} {rest}").rstrip()
        if status == "VRAM":
            return f"VRAM  {job_num or '-':>{w}}  {subject} {rest}".rstrip()
        if status == "RUNNING":
            desc = _describe_case(subject)
            full = f"{subject} {rest}".strip()
            return (
                f"RUN   {dash}  {full} - {desc}"
                if desc and not rest
                else f"RUN   {dash}  {full}"
            )
        if status == "PROGRESS":
            elapsed_s = f"{max(0.0, time.monotonic() - self._bar_started):.2f}s"
            prog_text = f"{subject} {rest}".strip()
            if self.current_case:
                desc = _describe_case(self.current_case)
                suffix = f" ({desc})" if desc else ""
                return (
                    f"PROG  {elapsed_s:>{w}}  {self.current_case} - {prog_text}{suffix}"
                )
            return f"PROG  {elapsed_s:>{w}}  {prog_text}"
        if status == "COMPLETED":
            return f"COMP  {dash}  {subject or 'Benchmark completed'} {rest}".rstrip()
        if status == "SUM":
            return f"SUM   {dash}  {subject} {rest}".rstrip()
        if status in _ALL_OUTCOMES:
            tag = _STATUS_SHORT.get(status, status)
            dur = re.match(r"^\(([^)]+)\)\s*(.*)$", rest)
            if dur:
                time_col, reason = dur[1], dur[2].strip()
            else:
                dur_sub = re.match(r"^\(([^)]+)\)$", subject)
                if dur_sub:
                    time_col = dur_sub[1]
                    sub_parts = rest.split(maxsplit=1)
                    subject = sub_parts[0] if sub_parts else ""
                    reason = sub_parts[1].strip() if len(sub_parts) > 1 else ""
                else:
                    time_col, reason = "-", rest.strip()
            if counter and re.match(r"^seed=\S+\s+\{", reason):
                tag = "DONE" if status == "PASS" else tag
                reason = re.sub(r"^seed=\S+\s+\{[^}]*\}\s*", "", reason).strip()
                base = f"{tag:<5} {job_num:>{w}}  {subject}".rstrip()
                return f"{base} - {reason}" if reason else base
            desc = _describe_case(subject) if not reason else ""
            base = f"{tag:<5} {time_col:>{w}}  {subject}".rstrip()
            tail = reason or desc
            return f"{base} - {tail}" if tail else base
        column = f"{job_num:>{w}}" if counter else dash
        if line.startswith(("WARNING:", "WARNING ")):
            return f"WARN  {column}  {line}"
        return f"INFO  {column}  {line}"

    def _heartbeat(self):
        while not self.stop.wait(self.log_interval):
            with self.lock:
                elapsed = time.monotonic() - self.step_started
                if (
                    (self.current_case or self.current_step == "LOADING")
                    and elapsed >= self._next_slow_warn
                    and not self._closed
                ):
                    label = self.current_case or self.current_job or "Loading model"
                    elapsed_s = f"{elapsed:.2f}s"
                    entry = (
                        f"[{self._stamp()}] PROG  {elapsed_s:>{self.time_width}}  "
                        f"{label} - still running"
                    )
                    self._flush_pending_bar()
                    self.lines.append(entry[:2048])
                    self._emit(entry)
                    self._next_slow_warn = elapsed + 60
                self._render()

    def update(self, message, *, job_counts=None):
        # File logs and IPC contain plain text only, even for colored backend logs.
        message = redact_text(_ANSI.sub("", str(message)))
        if self.sink is not None:
            self.sink(message)
        if not self.enabled and self._log_file is None and self._deferred_log is None:
            return
        with self.lock:
            if self._closed:
                return
            if job_counts is not None:
                self.job_counts["PASS"] = job_counts.get("PASS", 0)
                self.job_counts["FAIL"] = sum(
                    job_counts.get(status, 0)
                    for status in ("FAIL", "OOM", "TIMEOUT", "INTERRUPTED")
                )
            first = not self.lines
            for raw in message.replace("\r\n", "\n").splitlines():
                line = raw.rsplit("\r", 1)[-1].strip()
                if not line:
                    continue
                self._track_state(line)
                clean_line = re.sub(r"^\[(\d+)/(\d+)\]\s*", "", line)
                is_prog = clean_line.startswith("PROGRESS ")
                is_dl = self._is_download_bar(clean_line)
                bar_key = None
                if is_prog:
                    bar_key = ("PROG", self.current_case)
                elif is_dl:
                    bar_key = ("DL", clean_line.split(":", 1)[0])
                if bar_key is not None:
                    if self._active_bar != bar_key:
                        self._flush_pending_bar()
                        self._active_bar = bar_key
                        self._bar_started = time.monotonic()
                        append_bar = True
                    else:
                        append_bar = False
                    if is_dl:
                        elapsed_s = (
                            f"{max(0.0, time.monotonic() - self._bar_started):.2f}s"
                        )
                        formatted = (
                            f"DL    {elapsed_s:>{self.time_width}}  {clean_line}"
                        )
                    else:
                        formatted = self._aligned(line)
                    entry = f"[{self._stamp()}] {formatted}"
                    if append_bar or not self.lines:
                        self.lines.append(entry[:2048])
                    else:
                        self.lines[-1] = entry[:2048]
                    self._pending_file_bar = entry
                    continue
                self._flush_pending_bar()
                entry = f"[{self._stamp()}] {self._aligned(line)}"
                self.lines.append(entry[:2048])
                self._emit(entry)
            if first:
                self._render()

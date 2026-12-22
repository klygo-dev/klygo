"""Unit tests for Origin-Native Standard v2 benchmark statistics, parity, resume, and reporting."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from benchmarks.origin_raw import dataset, reporting, run, statistics, validation


class TestOriginRawStandard(unittest.TestCase):
    def test_timings_report_measurements_without_grades(self):
        stats = statistics.summarize_timings([[1000000], [1000000]], [[2000000], [3000000]])
        self.assertEqual(stats["overhead_pct"], 150)
        self.assertEqual(stats["ci95_exploratory"], [100, 200])
        self.assertEqual(stats["stability_range_pp"], 100)
        self.assertNotIn("classification", stats)
        self.assertNotIn("stability", stats)
        for row in stats["repeat_summaries"]:
            self.assertNotIn("classification", row)

    def test_paired_ratios_have_no_fps_targets(self):
        from benchmarks.performance.v2_summary import summarize

        rows = [dict(sha="test", frames=1, batch=1)]
        for source in ("mp4", "ram"):
            rows.append(dict(source=source, parity=True, median={}))
            for rep in range(2):
                for probe in ("O", "N0", "N1", "M0", "M1", "M2"):
                    rows.append(dict(source=source, probe=probe, rep=rep, n=1,
                                     fps=100 if probe == "O" else 25,
                                     host_gap_p95_p99_ms=[1, 2], first_host_ms=1, allocated=1))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "samples.jsonl"
            path.write_text("\n".join(map(json.dumps, rows)), encoding="utf8")
            reports = list(summarize(path))
        self.assertEqual(len(reports), 2)
        for report in reports:
            self.assertEqual(report["M0/O"], {"median": 0.25, "ci95": [0.25, 0.25]})

    def test_content_parity_validation_and_empty_outputs(self):
        r_a = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[10.0, 20.0, 50.0, 60.0]], dtype=np.float32),
                conf=np.array([0.9], dtype=np.float32),
                cls=np.array([0.0], dtype=np.float32),
            )
        )
        r_b = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[10.5, 20.1, 50.0, 59.8]], dtype=np.float32),
                conf=np.array([0.9], dtype=np.float32),
                cls=np.array([0.0], dtype=np.float32),
            )
        )
        r_bad = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.array([[25.0, 20.0, 50.0, 60.0]], dtype=np.float32),
                conf=np.array([0.9], dtype=np.float32),
                cls=np.array([0.0], dtype=np.float32),
            )
        )
        empty = SimpleNamespace(
            boxes=SimpleNamespace(
                xyxy=np.zeros((0, 4), dtype=np.float32),
                conf=np.zeros((0,), dtype=np.float32),
                cls=np.zeros((0,), dtype=np.float32),
            )
        )
        self.assertTrue(validation.check_output_parity("ultralytics/yolov8n", [r_a, empty], [r_b, empty], dtype="float16")["ok"])
        self.assertFalse(validation.check_output_parity("ultralytics/yolov8n", [r_a], [r_bad], dtype="float16")["ok"])

    def test_measure_single_model_counts_resume_and_guards(self):
        imgs = [Image.new("RGB", (32, 32), color=(i * 10, 0, 0)) for i in range(15)]
        entries = [{"image_id": 100 + i, "filename": f"{i:06d}.jpg"} for i in range(15)]

        orig_calls = []
        raw_calls = []

        class _DummyDetector:
            def __init__(self):
                self._predict_config = {"prompt": None}
                self.model = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(dtype="torch.float16")]))

            from klygo.models.detection.base import Detector
            _split_native_batch = Detector._split_native_batch

            def predict(self, images, *, native, verbose=False):
                if native is not True:
                    raise AssertionError("Expected native output")
                raw_calls.append(len(images))
                return [np.ones((1, 4), dtype=np.float16)]

        def fake_orig(img):
            orig_calls.append(img.size)
            return np.ones((1, 1, 4), dtype=np.float16)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            with patch("klygo.models.load", return_value=_DummyDetector()) as load_mock, \
                 patch("benchmarks.origin_raw.run.verify_runtime_precision", return_value=(True, "float16", "ok")), \
                 patch("benchmarks.origin_raw.run.make_original_runner", return_value=fake_orig):
                rec = run.measure_single_model(
                    "torch/tiny-yolov2-voc",
                    0,
                    entries,
                    imgs,
                    "deadbeef",
                    device="cuda:0",
                    dtype="float16",
                    warmup=10,
                    repeats=3,
                    confirmation_repeats=0,
                    output_dir=out_dir,
                    resume=True,
                )
            self.assertEqual(load_mock.call_args.kwargs["dtype"], "float16")
            self.assertEqual(rec["status"], "VALID")
            self.assertEqual(rec["initial"]["calls_per_side"], 45)
            # 15 parity + 10 warmup + 45 initial = 70 calls per side
            self.assertEqual(len(orig_calls), 70)
            self.assertEqual(len(raw_calls), 70)
            self.assertEqual(len(rec["raw_timings"]), 45)

            reporting.write_detail_report(out_dir, rec)
            paths = reporting.write_all_reports(out_dir, [rec])
            self.assertTrue(paths["summary_json"].is_file())
            self.assertTrue(paths["summary_csv"].is_file())
            self.assertTrue(paths["report_md"].is_file())
            self.assertTrue(paths["chart_png"].is_file())
            with paths["summary_csv"].open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["requested_dtype"], "float16")

            # Resume mismatch guard: changing commit or dtype must fail loudly
            with self.assertRaisesRegex(RuntimeError, "Cannot resume"):
                run.measure_single_model(
                    "torch/tiny-yolov2-voc",
                    0,
                    entries,
                    imgs,
                    "deadbeef",
                    device="cuda:0",
                    dtype="float32",
                    warmup=10,
                    repeats=3,
                    output_dir=out_dir,
                    resume=True,
                )


if __name__ == "__main__":
    unittest.main()

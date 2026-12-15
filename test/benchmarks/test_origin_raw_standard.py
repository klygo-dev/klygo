"""Unit tests for Origin-Raw Standard v1 benchmark statistics, parity, resume, and reporting."""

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
    def test_classification_boundaries(self):
        cases = [
            (-10.01, "MUCH_FASTER"),
            (-10.0, "FASTER"),
            (-5.01, "FASTER"),
            (-5.0, "EQUIVALENT"),
            (0.0, "EQUIVALENT"),
            (5.0, "EQUIVALENT"),
            (5.01, "SLOWER"),
            (10.0, "SLOWER"),
            (10.01, "MUCH_SLOWER"),
        ]
        for delta, expected in cases:
            with self.subTest(delta=delta):
                self.assertEqual(statistics.classify_overhead(delta), expected)

    def test_stability_bands_confirmation_and_outcome_resolution(self):
        # 1. Stable & equivalent: 3 repeats x 15 images = 45 calls per side
        o_ns = [[10_000_000] * 15 for _ in range(3)]
        r_ns = [[10_100_000] * 15 for _ in range(3)]
        s = statistics.summarize_timings(o_ns, r_ns)
        self.assertEqual(s["calls_per_side"], 45)
        self.assertEqual(s["classification"], "EQUIVALENT")
        self.assertEqual(s["stability"], "stable")
        self.assertLessEqual(s["stability_range_pp"], 3.0)
        self.assertFalse(statistics.needs_confirmation(s))
        self.assertEqual(statistics.resolve_outcome(True, s)[:2], ("VALID", "EQUIVALENT"))

        # 2. Moderate band (>3 to 5 pp) triggers confirmation if overhead > 5% or inconsistent
        o_mod = [[10_000_000] * 15 for _ in range(3)]
        r_mod = [[10_000_000] * 15, [10_200_000] * 15, [10_400_000] * 15]  # range = 4.0 pp
        s_mod = statistics.summarize_timings(o_mod, r_mod)
        self.assertEqual(s_mod["stability"], "moderate")
        self.assertGreater(s_mod["stability_range_pp"], 3.0)
        self.assertLessEqual(s_mod["stability_range_pp"], 5.0)

        # 3. Unstable (> 5 pp) triggers confirmation, and unstable confirmation -> INCONCLUSIVE (no classification)
        o_unst = [[10_000_000] * 15 for _ in range(5)]
        r_unst = [
            [10_000_000] * 15,
            [10_700_000] * 15,
            [10_100_000] * 15,
            [10_800_000] * 15,
            [10_200_000] * 15,
        ]
        s_conf = statistics.summarize_timings(o_unst, r_unst)
        self.assertEqual(s_conf["calls_per_side"], 75)  # 5 repeats * 15 = 75 per side (150 total)
        self.assertTrue(statistics.needs_confirmation(s_conf))
        status, cls, _ = statistics.resolve_outcome(True, s_mod, s_conf)
        self.assertEqual((status, cls), ("INCONCLUSIVE", None))

        # 4. Parity failure -> INVALID with classification None
        self.assertEqual(statistics.resolve_outcome(False, s)[:2], ("INVALID", None))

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

            def predict(self, images, mode="raw", verbose=False, **kwargs):
                raw_calls.append(len(images))
                return [np.ones((1, 4), dtype=np.float16)]

        def fake_orig(img):
            orig_calls.append(img.size)
            return [np.ones((1, 4), dtype=np.float16)]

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

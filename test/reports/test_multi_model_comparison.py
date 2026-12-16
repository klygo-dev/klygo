"""Acceptance tests (A01-A16) for multi-model, multi-seed, and multi-metric comparison."""

from __future__ import annotations

import copy
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rich.table import Table

from klygo import files, graphics, reports, utils


def _data_lines(ax):
    """Return data curve Line2D objects, excluding best/mosaic annotation markers."""
    return [
        line
        for line in ax.lines
        if line.get_gid() not in {"klygo_best_marker", "klygo_mosaic_marker"}
    ]


def _best_markers(ax):
    """Return best-checkpoint marker Line2D objects on an Axes."""
    return [line for line in ax.lines if line.get_gid() == "klygo_best_marker"]


class TestMultiModelComparison(unittest.TestCase):
    """Verify A01-A16 acceptance matrix for aggregate_runs, curves, bars, and tabulate."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = files.path(self.tmp.name)

    def tearDown(self) -> None:
        plt.close("all")
        self.tmp.cleanup()

    def _make_yolo_dir(
        self,
        name: str,
        seed: int | None,
        epochs: int,
        base_map: float,
        total_time: float = 100.0,
    ) -> str:
        run_dir = self.root / name
        files.mkdir(run_dir)
        cfg = {"model": "yolo11n.pt", "epochs": epochs, "close_mosaic": 2}
        if seed is not None:
            cfg["seed"] = seed
        files.save(run_dir / "args.yaml", cfg, overwrite=True, verbose=False)
        rows = []
        for ep in range(1, epochs + 1):
            frac = ep / max(1, epochs)
            rows.append({
                "epoch": ep,
                "train/box_loss": round(1.5 - 0.5 * frac, 4),
                "train/loss": round(2.0 - 0.8 * frac, 4),
                "val/loss": round(1.8 - 0.6 * frac, 4),
                "metrics/precision(B)": round(0.75 + 0.1 * frac, 4),
                "metrics/recall(B)": round(0.65 + 0.1 * frac, 4),
                "metrics/mAP50(B)": round(base_map + 0.15 + 0.08 * frac, 4),
                "metrics/mAP50-95(B)": round(base_map + 0.06 * frac, 4),
                "time": round(total_time * frac, 2),
            })
        files.save(run_dir / "results.csv", rows, overwrite=True, verbose=False)
        return str(run_dir)

    def _make_report(
        self,
        *,
        source: str = "runs/model/42",
        fmt: str = "yolo",
        seed: int | None = 42,
        axis: str = "epoch",
        coords: list[int] | None = None,
        metrics_history: dict[str, list[float | None]] | None = None,
        best_epoch: int | None = 3,
        best_step: int | None = None,
        best_metrics: dict[str, float] | None = None,
        total_time_s: float | None = 50.0,
        dataset_sha256: str | None = None,
        evaluation_protocol: str | None = None,
    ) -> dict:
        coords = coords if coords is not None else [1, 2, 3]
        history: dict = {axis: list(coords)}
        if metrics_history is None:
            history["mAP50-95"] = [0.4, 0.5, 0.6]
            history["mAP50"] = [0.6, 0.7, 0.8]
            history["train/loss"] = [1.5, 1.1, 0.8]
            history["val/loss"] = [1.4, 1.0, 0.9]
        else:
            history.update(metrics_history)
        cfg: dict = {"format": fmt, "axis": axis}
        if seed is not None:
            cfg["seed"] = seed
        if best_step is not None:
            cfg["best_step"] = best_step
        if dataset_sha256 is not None:
            cfg["dataset_sha256"] = dataset_sha256
        if evaluation_protocol is not None:
            cfg["evaluation_protocol"] = evaluation_protocol
        return {
            "source": source,
            "config": cfg,
            "best_epoch": best_epoch if axis == "epoch" else None,
            "total_time_s": total_time_s,
            "best_metrics": best_metrics
            if best_metrics is not None
            else {"mAP50-95": 0.6, "mAP50": 0.8, "val/loss": 0.9},
            "history": history,
        }

    # A01: 1 model x 1 seed
    def test_a01_single_model_single_seed_equivalence_and_no_mutation(self) -> None:
        run_dir = self._make_yolo_dir("yolo_s42", seed=42, epochs=4, base_map=0.50)
        report = reports.load(run_dir, format="yolo")
        snapshot = copy.deepcopy(report)

        agg_single_rep = reports.aggregate_runs({"YOLO": report})
        agg_list_rep = reports.aggregate_runs({"YOLO": [report]})
        agg_single_path = reports.aggregate_runs({"YOLO": run_dir})
        agg_list_path = reports.aggregate_runs({"YOLO": [run_dir]})

        self.assertEqual(agg_single_rep["table"], agg_list_rep["table"])
        self.assertEqual(agg_single_rep["per_seed"], agg_list_rep["per_seed"])
        self.assertEqual(agg_single_path["table"], agg_list_path["table"])
        self.assertEqual(report, snapshot)

        fig_direct = graphics.curves(report, metric="mAP50-95", show=False, return_figure=True)
        fig_agg = graphics.curves(agg_single_rep, metric="mAP50-95", show=False, return_figure=True)
        assert fig_direct is not None and fig_agg is not None
        try:
            d_lines = _data_lines(fig_direct.axes[0])
            a_lines = _data_lines(fig_agg.axes[0])
            self.assertEqual(len(d_lines), 1)
            self.assertEqual(len(a_lines), 1)
            np.testing.assert_allclose(d_lines[0].get_ydata(), a_lines[0].get_ydata(), atol=1e-4)
            # No uncertainty band for direct single report
            self.assertEqual(len(fig_direct.axes[0].collections), 0)
            self.assertEqual(report, snapshot)
        finally:
            plt.close(fig_direct)
            plt.close(fig_agg)

    # A02: 1 model x 3 seeds
    def test_a02_single_model_three_seeds_mean_band_and_per_seed(self) -> None:
        runs = [
            self._make_report(seed=s, metrics_history={"mAP50-95": [0.4 + i * 0.02, 0.5 + i * 0.02, 0.6 + i * 0.02]})
            for i, s in enumerate((42, 43, 44))
        ]
        group = reports.aggregate_runs({"YOLO": runs}, metric_names=("mAP50-95",))

        fig_mean = graphics.curves(group, metric="mAP50-95", show=False, return_figure=True)
        fig_seed = graphics.curves(group, metric="mAP50-95", per_seed=True, show=False, return_figure=True)
        assert fig_mean is not None and fig_seed is not None
        try:
            self.assertEqual(len(_data_lines(fig_mean.axes[0])), 1)
            self.assertEqual(len(fig_mean.axes[0].collections), 1)  # +-1 std band
            self.assertEqual(len(_data_lines(fig_seed.axes[0])), 3)
            self.assertEqual(len(fig_seed.axes[0].collections), 0)  # no band
        finally:
            plt.close(fig_mean)
            plt.close(fig_seed)

    # A03: 3 models x 1 seed
    def test_a03_three_models_single_seed(self) -> None:
        r1 = self._make_report(source="runs/m1/42", best_metrics={"mAP50-95": 0.55})
        r2 = self._make_report(source="runs/m2/42", best_metrics={"mAP50-95": 0.62})
        r3 = self._make_report(source="runs/m3/42", best_metrics={"mAP50-95": 0.68})
        group = reports.aggregate_runs({"M1": r1, "M2": r2, "M3": r3}, metric_names=("mAP50-95",))
        self.assertEqual(len(group["table"]), 3)
        self.assertEqual(len(group["per_seed"]), 3)

        fig_c = graphics.curves(group, metric="mAP50-95", show=False, return_figure=True)
        fig_b_agg = graphics.bars(group, metrics=("mAP50-95",), show=False, return_figure=True)
        fig_b_tbl = graphics.bars(group["table"], metrics=("mAP50-95",), show=False, return_figure=True)
        assert fig_c is not None and fig_b_agg is not None and fig_b_tbl is not None
        try:
            self.assertEqual(len(_data_lines(fig_c.axes[0])), 3)
            h_agg = [p.get_height() for p in fig_b_agg.axes[0].patches]
            h_tbl = [p.get_height() for p in fig_b_tbl.axes[0].patches]
            self.assertEqual(h_agg, h_tbl)
        finally:
            plt.close(fig_c)
            plt.close(fig_b_agg)
            plt.close(fig_b_tbl)

    # A04: 3 models x 3 seeds x 2 metrics
    def test_a04_three_models_three_seeds_two_metrics_and_color_consistency(self) -> None:
        grouped_in = {}
        for m_idx, name in enumerate(("YOLO", "DETR", "RFDETR")):
            grouped_in[name] = [
                self._make_report(
                    seed=42 + s_idx,
                    metrics_history={
                        "mAP50-95": [0.4 + 0.05 * m_idx + 0.01 * s_idx, 0.5 + 0.05 * m_idx, 0.6 + 0.05 * m_idx],
                        "mAP50": [0.6 + 0.04 * m_idx, 0.7 + 0.04 * m_idx, 0.8 + 0.04 * m_idx],
                    },
                    best_metrics={"mAP50-95": 0.6 + 0.05 * m_idx, "mAP50": 0.8 + 0.04 * m_idx},
                )
                for s_idx in range(3)
            ]
        group = reports.aggregate_runs(grouped_in, metric_names=("mAP50-95", "mAP50"))
        self.assertEqual(len(group["table"]), 3)
        self.assertEqual(len(group["per_seed"]), 9)

        fig_mean = graphics.curves(group, metric=["mAP50-95", "mAP50"], cols=2, show=False, return_figure=True)
        fig_seed = graphics.curves(group, metric=["mAP50-95", "mAP50"], cols=2, per_seed=True, show=False, return_figure=True)
        fig_bars = graphics.bars(group, metrics=("mAP50-95", "mAP50"), show=False, return_figure=True)
        assert fig_mean is not None and fig_seed is not None and fig_bars is not None
        try:
            self.assertEqual(len(fig_mean.axes), 2)
            self.assertEqual(len(_data_lines(fig_mean.axes[0])), 3)
            self.assertEqual(len(_data_lines(fig_mean.axes[1])), 3)
            # Same colors across panels by group order
            c0 = [line.get_color() for line in _data_lines(fig_mean.axes[0])]
            c1 = [line.get_color() for line in _data_lines(fig_mean.axes[1])]
            self.assertEqual(c0, c1)

            self.assertEqual(len(fig_seed.axes), 2)
            self.assertEqual(len(_data_lines(fig_seed.axes[0])), 9)
            self.assertEqual(len(_data_lines(fig_seed.axes[1])), 9)

            # 3 models x 2 metrics = 6 bars
            self.assertEqual(len(fig_bars.axes[0].patches), 6)
        finally:
            plt.close(fig_mean)
            plt.close(fig_seed)
            plt.close(fig_bars)

    # A05: 2 groups with 3 and 1 seed
    def test_a05_mixed_multi_seed_and_single_seed_groups(self) -> None:
        yolo = [self._make_report(seed=s) for s in (42, 43, 44)]
        detr = self._make_report(seed=42, fmt="transformers")
        mixed = reports.aggregate_runs({"YOLO": yolo, "DETR": detr}, metric_names=("mAP50-95",))
        self.assertEqual(mixed["table"][0]["seeds"], 3)
        self.assertEqual(mixed["table"][1]["seeds"], 1)
        self.assertEqual(mixed["table"][1]["mAP50-95_std"], 0.0)
        self.assertEqual(mixed["table"][1]["mAP50-95_n_valid"], 1)

        fig_m = graphics.curves(mixed, metric="mAP50-95", show=False, return_figure=True)
        fig_s = graphics.curves(mixed, metric="mAP50-95", per_seed=True, show=False, return_figure=True)
        assert fig_m is not None and fig_s is not None
        try:
            self.assertEqual(len(_data_lines(fig_m.axes[0])), 2)
            self.assertEqual(len(_data_lines(fig_s.axes[0])), 4)
        finally:
            plt.close(fig_m)
            plt.close(fig_s)

    # A06 & A07: finite stats, ddof=0, None gaps, single valid point marker
    def test_a06_a07_finite_stats_and_missing_gaps(self) -> None:
        s1 = self._make_report(seed=1, coords=[1, 2, 3], metrics_history={"mAP50-95": [0.6, 0.6, None]})
        s2 = self._make_report(seed=2, coords=[1, 2, 3], metrics_history={"mAP50-95": [0.8, None, None]})
        group = reports.aggregate_runs({"G": [s1, s2]}, metric_names=("mAP50-95",))
        g = group["groups"]["G"]
        self.assertEqual(g["history_mean"]["mAP50-95"], [0.7, 0.6, None])
        self.assertEqual(g["history_std"]["mAP50-95"], [0.1, 0.0, None])
        self.assertEqual(g["history_n_valid"]["mAP50-95"], [2, 1, 0])

        fig = graphics.curves(group, metric="mAP50-95", show=False, return_figure=True)
        assert fig is not None
        try:
            ys = _data_lines(fig.axes[0])[0].get_ydata()
            self.assertTrue(np.isnan(ys[2]))
        finally:
            plt.close(fig)

        # Single valid point should use marker='o'
        one_pt = self._make_report(coords=[1, 2], metrics_history={"mAP50-95": [None, 0.5]})
        fig_pt = graphics.curves(one_pt, metric="mAP50-95", show=False, return_figure=True)
        assert fig_pt is not None
        try:
            self.assertEqual(_data_lines(fig_pt.axes[0])[0].get_marker(), "o")
        finally:
            plt.close(fig_pt)

    # A08: step vs epoch rejection and coordinate union
    def test_a08_axis_mismatch_and_coordinate_union(self) -> None:
        r_ep = self._make_report(axis="epoch", coords=[1, 2], metrics_history={"mAP50-95": [0.4, 0.5]})
        r_st = self._make_report(axis="step", coords=[10, 20], best_step=20, metrics_history={"mAP50-95": [0.4, 0.5]})
        with self.assertRaises(ValueError):
            reports.aggregate_runs({"Mix": [r_ep, r_st]})

        agg_ep = reports.aggregate_runs({"EP": r_ep})
        agg_st = reports.aggregate_runs({"ST": r_st})
        combined = {"groups": {"EP": agg_ep["groups"]["EP"], "ST": agg_st["groups"]["ST"]}}
        with self.assertRaises(ValueError):
            graphics.curves(combined, metric="mAP50-95", show=False)

        r_a = self._make_report(seed=1, coords=[1, 3], metrics_history={"mAP50-95": [0.4, 0.6]})
        r_b = self._make_report(seed=2, coords=[2, 3], metrics_history={"mAP50-95": [0.5, 0.8]})
        agg_union = reports.aggregate_runs({"U": [r_a, r_b]})
        self.assertEqual(agg_union["groups"]["U"]["history_mean"]["epoch"], [1, 2, 3])
        self.assertEqual(agg_union["groups"]["U"]["history_n_valid"]["mAP50-95"], [1, 1, 2])

    # A09: selected by loss while AP peaks elsewhere
    def test_a09_best_marker_and_table_follow_loss_selected_epoch(self) -> None:
        run_dir = self.root / "loss_sel"
        files.mkdir(run_dir)
        files.save(
            run_dir / "results.csv",
            [
                {"epoch": 1, "val_loss": 2.0, "metrics/mAP50-95(B)": 0.40},
                {"epoch": 2, "val_loss": 0.9, "metrics/mAP50-95(B)": 0.55},  # min val_loss
                {"epoch": 3, "val_loss": 1.2, "metrics/mAP50-95(B)": 0.70},  # max AP
            ],
            overwrite=True,
            verbose=False,
        )
        rep = reports.load(run_dir, format="yolo", best="val/loss")
        self.assertEqual(rep["best_epoch"], 2)
        self.assertAlmostEqual(rep["best_metrics"]["mAP50-95"], 0.55)

        agg = reports.aggregate_runs({"M": rep}, metric_names=("val/loss", "mAP50-95"))
        self.assertAlmostEqual(agg["table"][0]["mAP50-95_mean"], 0.55)

        fig = graphics.curves(rep, metric=["val/loss", "mAP50-95"], best_marker=True, show=False, return_figure=True)
        assert fig is not None
        try:
            m0 = _best_markers(fig.axes[0])
            m1 = _best_markers(fig.axes[1])
            self.assertEqual(len(m0), 1)
            self.assertEqual(len(m1), 1)
            self.assertEqual(list(m0[0].get_xdata()), [2.0])
            self.assertAlmostEqual(float(m0[0].get_ydata()[0]), 0.9)
            self.assertEqual(list(m1[0].get_xdata()), [2.0])
            self.assertAlmostEqual(float(m1[0].get_ydata()[0]), 0.55)
        finally:
            plt.close(fig)

    # A10: warnings on missing metric, missing seed, missing best_epoch/step, multi-seed mean best_marker
    def test_a10_warnings_and_no_fabricated_values(self) -> None:
        # Missing seed -> "(run 1)" label, not filename guess
        r_noseed = self._make_report(source="runs/model/42", seed=None, best_epoch=None)
        agg_ns = reports.aggregate_runs({"M": [r_noseed]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig = graphics.curves(agg_ns, metric="mAP50-95", per_seed=True, best_marker=True, show=False, return_figure=True)
        assert fig is not None
        try:
            self.assertEqual(_data_lines(fig.axes[0])[0].get_label(), "M (run 1)")
            self.assertEqual(len(_best_markers(fig.axes[0])), 0)
            self.assertTrue(any("best_marker" in str(w.message) for w in caught))
        finally:
            plt.close(fig)

        # Multi-seed mean with best_marker=True warns and skips marker
        r_a = self._make_report(seed=1, best_epoch=2)
        r_b = self._make_report(seed=2, best_epoch=3)
        agg_multi = reports.aggregate_runs({"M": [r_a, r_b]})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig_m = graphics.curves(agg_multi, metric="mAP50-95", best_marker=True, show=False, return_figure=True)
        assert fig_m is not None
        try:
            self.assertEqual(len(_best_markers(fig_m.axes[0])), 0)
            self.assertTrue(any("per_seed=True" in str(w.message) for w in caught))
        finally:
            plt.close(fig_m)

        # Partial missing metric across groups warns naming missing group
        r_only_loss = self._make_report(metrics_history={"val/loss": [1.0, 0.8, 0.7]}, best_metrics={"val/loss": 0.7})
        agg_part = reports.aggregate_runs({"HasAP": r_a, "NoAP": r_only_loss}, metric_names=("mAP50-95", "val/loss"))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fig_p = graphics.curves(agg_part, metric=["mAP50-95", "val/loss"], show=False, return_figure=True)
        assert fig_p is not None
        try:
            self.assertEqual(len(_data_lines(fig_p.axes[0])), 1)
            self.assertEqual(len(_data_lines(fig_p.axes[1])), 2)
            self.assertTrue(any("NoAP" in str(w.message) for w in caught))
        finally:
            plt.close(fig_p)

        # Single report bars with missing requested metrics raises listing available
        with self.assertRaisesRegex(ValueError, "Available metrics"):
            graphics.bars(r_only_loss, metrics=("mAP50-95",), show=False)
        with self.assertRaisesRegex(ValueError, "metric_names"):
            graphics.bars(agg_part, metrics=("nonexistent",), show=False)

    # A11: invalid inputs & grid too small leave no open figures
    def test_a11_invalid_inputs_and_no_leaked_figures(self) -> None:
        rep = self._make_report()
        agg = reports.aggregate_runs({"M": rep})
        before = set(plt.get_fignums())

        # aggregate_runs invalid inputs
        with self.assertRaises(TypeError):
            reports.aggregate_runs({"M": b"runs/a"})  # type: ignore[dict-item]
        with self.assertRaises(TypeError):
            reports.aggregate_runs({"M": [[rep]]})  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            reports.aggregate_runs({"M": {}})
        with self.assertRaises(TypeError):
            reports.aggregate_runs({"M": [123]})  # type: ignore[list-item]

        # curves invalid inputs
        with self.assertRaises(TypeError):
            graphics.curves({"M": rep}, metric="mAP50-95", show=False)
        with self.assertRaises(ValueError):
            graphics.curves(agg, metric=[], show=False)
        with self.assertRaises(ValueError):
            graphics.curves(agg, metric=["auto"], show=False)
        with self.assertRaises(ValueError):
            graphics.curves(agg, metric=["mAP50-95", "mAP50-95"], show=False)
        with self.assertRaises(TypeError):
            graphics.curves(agg, metric=[["mAP50-95"]], show=False)  # type: ignore[list-item]
        with self.assertRaises(ValueError):
            graphics.curves(agg, metric=["does_not_exist"], show=False)
        with self.assertRaises(TypeError):
            graphics.curves(agg, metric=["mAP50-95", "mAP50"], rows=True, show=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            graphics.curves(agg, metric=["mAP50-95", "mAP50"], cols=0, show=False)
        with self.assertRaises(ValueError):
            graphics.curves(agg, metric=["mAP50-95", "mAP50", "val/loss"], rows=1, cols=2, show=False)

        # bars invalid raw mapping
        with self.assertRaises(TypeError):
            graphics.bars({"M": rep}, metrics=("mAP50-95",), show=False)

        self.assertEqual(set(plt.get_fignums()), before)

    # A12 & A13: backward compatibility, return types, layout, save_path, dpi, figsize
    def test_a12_a13_legacy_compat_and_figure_contract(self) -> None:
        legacy = {
            "S1": {
                "history_mean": {"epoch": [1, 2], "train/box_loss": [1.5, 1.1]},
                "history_std": {"train/box_loss": [0.1, 0.05]},
            }
        }
        res_none = graphics.curves(grouped_runs=legacy, metric="box_loss", band=True, show=False)
        self.assertIsNone(res_none)

        rep = self._make_report()
        out_png = self.root / "multi.png"
        fig = graphics.curves(
            rep,
            metric=["train/loss", "val/loss", "mAP50-95"],
            figsize=(12, 8),
            dpi=150,
            title="All Metrics",
            show=False,
            save_path=out_png,
            return_figure=True,
        )
        assert fig is not None
        try:
            # 3 metrics -> default 2x2 grid with 1 extra Axes removed -> 3 Axes
            self.assertEqual(len(fig.axes), 3)
            np.testing.assert_allclose(fig.get_size_inches(), (12.0, 8.0))
            self.assertTrue(files.is_file(out_png))
        finally:
            plt.close(fig)

        # Single report bars directly
        out_bar = self.root / "bar.png"
        fig_bar = graphics.bars(rep, metrics=("mAP50-95",), show=False, save_path=out_bar, return_figure=True)
        assert fig_bar is not None
        try:
            self.assertEqual(len(fig_bar.axes[0].patches), 1)
            self.assertAlmostEqual(fig_bar.axes[0].patches[0].get_height(), 0.6)
            self.assertTrue(files.is_file(out_bar))
        finally:
            plt.close(fig_bar)

    # A14: tabulate(show=False) returns Rich Table silently
    def test_a14_tabulate_with_report_table_and_per_seed(self) -> None:
        r1 = self._make_report(seed=42)
        r2 = self._make_report(seed=43)
        group = reports.aggregate_runs({"M1": [r1, r2]}, metric_names=("mAP50-95",))

        buf = io.StringIO()
        with redirect_stdout(buf):
            t_best = utils.tabulate(r1["best_metrics"], show=False)
            t_table = utils.tabulate(group["table"], show=False)
            t_seed = utils.tabulate(group["per_seed"], show=False)
        self.assertEqual(buf.getvalue(), "")
        self.assertIsInstance(t_best, Table)
        self.assertIsInstance(t_table, Table)
        self.assertIsInstance(t_seed, Table)
        self.assertEqual(t_table.row_count, 1)
        self.assertEqual(t_seed.row_count, 2)

    # A15: compare_pair fingerprint & protocol validation preserved
    def test_a15_compare_pair_guards_preserved(self) -> None:
        a = self._make_report(fmt="yolo", dataset_sha256="aaa", evaluation_protocol="coco")
        b = self._make_report(fmt="yolo", dataset_sha256="bbb", evaluation_protocol="coco")
        with self.assertRaisesRegex(ValueError, "dataset fingerprint"):
            reports.aggregate_runs({"A": a, "B": b}, compare_pair=("A", "B"))

        c = self._make_report(fmt="yolo", dataset_sha256="aaa")
        d = self._make_report(fmt="transformers", dataset_sha256="aaa")
        with self.assertRaisesRegex(ValueError, "evaluation_protocol"):
            reports.aggregate_runs({"C": c, "D": d}, compare_pair=("C", "D"))

    # A16: all 10 supported formats load & plot
    def test_a16_all_ten_formats_load_and_plot(self) -> None:
        def _jsonl(path, rows):
            files.mkdir(path.parent)
            with path.open("w", encoding="utf-8") as stream:
                stream.write("\n".join(json.dumps(r) for r in rows))

        # 7 formats requiring no optional event reader
        non_event_fixtures = []

        # 1. yolo
        d = self.root / "fmt_yolo"
        files.mkdir(d)
        files.save(d / "results.csv", [{"epoch": 1, "metrics/mAP50-95(B)": 0.5}, {"epoch": 2, "metrics/mAP50-95(B)": 0.6}], verbose=False)
        non_event_fixtures.append(("yolo", d, "mAP50-95"))

        # 2. torch
        d = self.root / "fmt_torch"
        files.mkdir(d)
        files.save(d / "results.csv", [{"epoch": 1, "val_loss": 1.2}, {"epoch": 2, "val_loss": 0.8}], verbose=False)
        non_event_fixtures.append(("torch", d, "val/loss"))

        # 3. keras (csv)
        d = self.root / "fmt_keras"
        files.mkdir(d)
        files.save(d / "history.csv", [{"epoch": 0, "val_loss": 1.5}, {"epoch": 1, "val_loss": 0.9}], verbose=False)
        non_event_fixtures.append(("keras", d, "val/loss"))

        # 4. rfdetr (csv)
        d = self.root / "fmt_rfdetr"
        files.mkdir(d)
        files.save(d / "metrics.csv", [{"epoch": 0, "val/mAP_50_95": 0.4}, {"epoch": 1, "val/mAP_50_95": 0.5}], verbose=False)
        non_event_fixtures.append(("rfdetr", d, "mAP50-95"))

        # 5. transformers
        d = self.root / "fmt_transformers"
        files.mkdir(d)
        files.save(d / "trainer_state.json", {"log_history": [{"step": 1, "loss": 2.0}, {"step": 2, "eval_loss": 1.1}]}, verbose=False)
        non_event_fixtures.append(("transformers", d, "val/loss"))

        # 6. mmdet
        d = self.root / "fmt_mmdet"
        _jsonl(d / "vis_data/scalars.json", [{"iter": 10, "coco/bbox_mAP": 0.35}, {"iter": 20, "coco/bbox_mAP": 0.45}])
        non_event_fixtures.append(("mmdet", d, "mAP50-95"))

        # 7. detectron2
        d = self.root / "fmt_detectron2"
        _jsonl(d / "metrics.json", [{"iteration": 10, "bbox/AP": 35.0}, {"iteration": 20, "bbox/AP": 45.0}])
        non_event_fixtures.append(("detectron2", d, "mAP50-95"))

        for fmt, path, metric_key in non_event_fixtures:
            with self.subTest(format=fmt):
                rep = reports.load(path, format=fmt)
                fig_c = graphics.curves(rep, metric="auto", best_marker=True, show=False, return_figure=True)
                fig_b = graphics.bars(rep, metrics=(metric_key,), show=False, return_figure=True)
                assert fig_c is not None and fig_b is not None
                try:
                    self.assertGreaterEqual(len(_data_lines(fig_c.axes[0])), 1)
                    self.assertEqual(len(fig_b.axes[0].patches), 1)
                finally:
                    plt.close(fig_c)
                    plt.close(fig_b)

        # 8 & 9. super_gradients and tensorflow (optional tensorboard)
    def test_a16_tensorboard_formats_load_and_plot(self) -> None:
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            self.skipTest("Torch and TensorBoard are required for super_gradients/tensorflow event fixtures")
        for fmt, tag, metric_key in (
            ("super_gradients", "valid_map@0.50:0.95", "mAP50-95"),
            ("tensorflow", "Loss/total_loss", "train/loss"),
        ):
            with self.subTest(format=fmt):
                d = self.root / f"fmt_{fmt}"
                with SummaryWriter(str(d)) as writer:
                    writer.add_scalar(tag, 0.5, 1)
                    writer.add_scalar(tag, 0.6, 2)
                rep = reports.load(d, format=fmt)
                fig_c = graphics.curves(rep, metric="auto", best_marker=True, show=False, return_figure=True)
                fig_b = graphics.bars(rep, metrics=(metric_key,), show=False, return_figure=True)
                assert fig_c is not None and fig_b is not None
                try:
                    self.assertGreaterEqual(len(_data_lines(fig_c.axes[0])), 1)
                    self.assertEqual(len(fig_b.axes[0].patches), 1)
                finally:
                    plt.close(fig_c)
                    plt.close(fig_b)

    # 10. paddledet (optional visualdl)
    def test_a16_visualdl_format_load_and_plot(self) -> None:
        try:
            expanduser = os.path.expanduser
            with patch("os.path.expanduser", side_effect=lambda p: str(self.root) if p == "~" else expanduser(p)):
                from visualdl import LogWriter
        except ImportError:
            self.skipTest("VisualDL is required for paddledet event fixture")
        d = self.root / "fmt_paddledet"
        with LogWriter(logdir=str(d)) as writer:
            writer.add_scalar(tag="loss", step=1, value=2.5)
            writer.add_scalar(tag="loss", step=2, value=1.8)
        rep = reports.load(d, format="paddledet", best="train/loss")
        fig_c = graphics.curves(rep, metric="auto", best_marker=True, show=False, return_figure=True)
        fig_b = graphics.bars(rep, metrics=("train/loss",), show=False, return_figure=True)
        assert fig_c is not None and fig_b is not None
        try:
            self.assertGreaterEqual(len(_data_lines(fig_c.axes[0])), 1)
            self.assertEqual(len(fig_b.axes[0].patches), 1)
        finally:
            plt.close(fig_c)
            plt.close(fig_b)


if __name__ == "__main__":
    unittest.main()

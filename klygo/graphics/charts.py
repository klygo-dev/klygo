"""Publication-ready single- and multi-panel charts for experiment reports."""

from __future__ import annotations

import math
from os import PathLike
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
import warnings

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np

from klygo import validators

from ._render import _finalize_figure


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _report_label(report: Mapping[str, Any]) -> str:
    source = report.get("source")
    if isinstance(source, (str, PathLike)) and str(source).strip():
        name = Path(source).name
        return name if name else str(source)
    config = report.get("config")
    if isinstance(config, Mapping) and config.get("format"):
        return str(config["format"])
    return "run"


def _is_group_mapping(value: Any) -> bool:
    return isinstance(value, Mapping) and ("history_mean" in value or "runs" in value)


def _is_single_report(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    if _is_group_mapping(value):
        return False
    if "groups" in value and isinstance(value.get("groups"), Mapping):
        return False
    history = value.get("history")
    config = value.get("config")
    if not isinstance(history, Mapping) or not isinstance(config, Mapping):
        return False
    if _is_group_mapping(history) or _is_group_mapping(config):
        return False
    return True


def _is_aggregate_result(value: Any) -> bool:
    if not isinstance(value, Mapping) or "groups" not in value:
        return False
    groups = value.get("groups")
    if not isinstance(groups, Mapping):
        return False
    if not groups:
        return True
    return all(_is_group_mapping(item) for item in groups.values())


def _is_raw_report_mapping(value: Any) -> bool:
    if not isinstance(value, Mapping) or not value:
        return False
    if _is_single_report(value) or _is_aggregate_result(value):
        return False
    for item in value.values():
        if _is_single_report(item):
            return True
        if isinstance(item, (list, tuple)) and item and all(
            _is_single_report(elem) or isinstance(elem, (str, PathLike))
            for elem in item
        ):
            return True
    return False


def _infer_group_axis(group: Mapping[str, Any]) -> str:
    if "axis" in group and group["axis"] is not None:
        return str(group["axis"])
    runs = group.get("runs") or []
    if runs and isinstance(runs[0], Mapping):
        cfg = runs[0].get("config")
        if isinstance(cfg, Mapping) and cfg.get("axis"):
            return str(cfg["axis"])
    hmean = group.get("history_mean")
    if isinstance(hmean, Mapping) and "step" in hmean and "epoch" not in hmean:
        return "step"
    return "epoch"


def _normalize_curves_groups(grouped_runs: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    if not grouped_runs:
        raise ValueError("grouped_runs must contain at least one group")
    if _is_single_report(grouped_runs):
        history = grouped_runs["history"]
        config = grouped_runs["config"]
        axis = config.get("axis") or ("epoch" if "epoch" in history else "step" if "step" in history else "epoch")
        return {
            _report_label(grouped_runs): {
                "runs": [grouped_runs],
                "axis": str(axis),
                "history_mean": history,
                "history_std": {},
                "_single_report": True,
            }
        }
    if _is_aggregate_result(grouped_runs):
        groups = grouped_runs["groups"]
        if not groups:
            raise ValueError("grouped_runs must contain at least one group")
        return {str(k): v for k, v in groups.items()}
    if _is_raw_report_mapping(grouped_runs):
        raise TypeError(
            "Raw mapping of model names to reports must be passed through "
            "reports.aggregate_runs(...) before calling graphics.curves()"
        )
    normalized: dict[str, Mapping[str, Any]] = {}
    for key, val in grouped_runs.items():
        if not isinstance(val, Mapping):
            raise TypeError(
                f"grouped_runs[{key!r}] must be a group mapping; pass raw runs through "
                "reports.aggregate_runs(...) first"
            )
        normalized[str(key)] = val
    return normalized


def _resolve_metric_key(mapping: Mapping[str, Any], metric_name: str, split: str) -> Optional[str]:
    if metric_name in mapping:
        return metric_name
    prefixed = f"{split}/{metric_name}"
    if prefixed in mapping:
        return prefixed
    return None


def _available_metric_keys(groups: Mapping[str, Mapping[str, Any]], *, per_seed: bool) -> list[str]:
    available: set[str] = set()
    for group in groups.values():
        if per_seed:
            runs = group.get("runs") or []
            for run in runs:
                if isinstance(run, Mapping):
                    available.update(run.get("history", {}).keys())
        else:
            available.update(group.get("history_mean", {}).keys())
    return sorted(available - {"epoch", "step", "time"})


def _place_best_marker(
    ax: Axes,
    run: Mapping[str, Any],
    *,
    axis: str,
    key: str,
    xs: np.ndarray,
    ys: np.ndarray,
    color: Any,
    label: str,
) -> None:
    coord = run.get("best_epoch") if axis == "epoch" else run.get("config", {}).get("best_step")
    if not _is_finite_number(coord):
        warnings.warn(
            f"Skipping best_marker for {label!r}: selected {axis} coordinate is missing",
            UserWarning,
            stacklevel=4,
        )
        return
    target = float(coord)
    match_idx: Optional[int] = None
    for idx, x_val in enumerate(xs):
        if np.isfinite(x_val) and math.isclose(float(x_val), target, rel_tol=0.0, abs_tol=1e-9):
            match_idx = idx
            break
    if match_idx is None or not np.isfinite(ys[match_idx]):
        warnings.warn(
            f"Skipping best_marker for {label!r}: metric {key!r} is missing at {axis}={coord}",
            UserWarning,
            stacklevel=4,
        )
        return
    ax.plot(
        [float(xs[match_idx])],
        [float(ys[match_idx])],
        linestyle="None",
        marker="*",
        markersize=9,
        color=color,
        zorder=5,
        gid="klygo_best_marker",
    )


def _plot_curves_panel(
    ax: Axes,
    groups: Mapping[str, Mapping[str, Any]],
    *,
    metric_name: str,
    split: str,
    axis: str,
    band: bool,
    per_seed: bool,
    mosaic_marker: str | int | None,
    best_marker: bool,
    group_colors: Optional[Mapping[str, Any]],
    warn_missing: bool,
    panel_title: Optional[str],
) -> None:
    display_key = metric_name if "/" in metric_name else f"{split}/{metric_name}"
    for group in groups.values():
        sample_hist = (
            group.get("runs", [{}])[0].get("history", {})
            if per_seed and group.get("runs")
            else group.get("history_mean", {})
        )
        resolved = _resolve_metric_key(sample_hist, metric_name, split)
        if resolved is not None:
            display_key = resolved
            break

    mosaic_epoch: Optional[int] = None
    missing_groups: list[str] = []
    line_styles = ["-", "--", ":", "-."]

    for name, group in groups.items():
        runs = group.get("runs", [])
        is_single_report = bool(group.get("_single_report"))
        color_kw: dict[str, Any] = (
            {"color": group_colors[name]} if group_colors is not None and name in group_colors else {}
        )

        if (
            mosaic_marker == "auto"
            and mosaic_epoch is None
            and runs
            and axis == "epoch"
            and runs[0].get("config", {}).get("format", "yolo") == "yolo"
        ):
            cfg = runs[0].get("config", {})
            epochs_val = cfg.get("epochs")
            close_m = cfg.get("close_mosaic")
            if isinstance(epochs_val, int) and isinstance(close_m, int) and close_m > 0:
                mosaic_epoch = max(1, epochs_val - close_m + 1)

        if per_seed:
            plotted_any = False
            for idx, run in enumerate(runs):
                hist = run.get("history", {})
                key = _resolve_metric_key(hist, metric_name, split)
                if key is None:
                    continue
                plotted_any = True
                ys = np.asarray(hist[key], dtype=np.float64)
                xs = np.asarray(hist.get(axis, list(range(1, len(ys) + 1))), dtype=np.float64)
                single_pt = int(np.count_nonzero(np.isfinite(xs) & np.isfinite(ys))) == 1
                seed_val = run.get("config", {}).get("seed")
                run_label = (
                    f"{name} (seed {seed_val})" if seed_val is not None else f"{name} (run {idx + 1})"
                )
                (line,) = ax.plot(
                    xs,
                    ys,
                    linestyle=line_styles[idx % len(line_styles)],
                    marker="o" if single_pt else None,
                    label=run_label,
                    **color_kw,
                )
                if best_marker:
                    _place_best_marker(
                        ax,
                        run,
                        axis=axis,
                        key=key,
                        xs=xs,
                        ys=ys,
                        color=line.get_color(),
                        label=run_label,
                    )
            if not plotted_any:
                missing_groups.append(name)
        else:
            hmean = group.get("history_mean", {})
            hstd = group.get("history_std", {})
            key = _resolve_metric_key(hmean, metric_name, split)
            if key is None:
                missing_groups.append(name)
                continue
            ys = np.asarray(hmean[key], dtype=np.float64)
            xs = np.asarray(hmean.get(axis, list(range(1, len(ys) + 1))), dtype=np.float64)
            single_pt = int(np.count_nonzero(np.isfinite(xs) & np.isfinite(ys))) == 1
            (line,) = ax.plot(
                xs,
                ys,
                linewidth=1.8,
                marker="o" if single_pt else None,
                label=name,
                **color_kw,
            )
            if band and not is_single_report and key in hstd:
                sd = np.asarray(hstd[key], dtype=np.float64)
                ax.fill_between(xs, ys - sd, ys + sd, color=line.get_color(), alpha=0.16)
            if best_marker:
                if is_single_report or len(runs) == 1:
                    _place_best_marker(
                        ax,
                        runs[0],
                        axis=axis,
                        key=key,
                        xs=xs,
                        ys=ys,
                        color=line.get_color(),
                        label=name,
                    )
                else:
                    warnings.warn(
                        f"Skipping best_marker for multi-seed mean group {name!r}; "
                        "pass per_seed=True to mark each run's selected checkpoint",
                        UserWarning,
                        stacklevel=3,
                    )

    if missing_groups and (warn_missing or len(missing_groups) < len(groups)):
        warnings.warn(
            f"Metric {metric_name!r} is missing in group(s): {', '.join(missing_groups)}",
            UserWarning,
            stacklevel=3,
        )

    if isinstance(mosaic_marker, int):
        mosaic_epoch = mosaic_marker
    if mosaic_epoch is not None:
        ax.axvline(
            mosaic_epoch,
            color="#555555",
            linestyle=":",
            linewidth=1.2,
            label=f"close_mosaic (epoch {mosaic_epoch})",
            gid="klygo_mosaic_marker",
        )

    ax.set_xlabel(axis.title())
    ax.set_ylabel(display_key)
    ax.set_title(display_key if panel_title is None else panel_title)
    ax.grid(True, linestyle="--", alpha=0.35)
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(fontsize=8)


def partitions(
    summary: Sequence[Mapping[str, Any]],
    *,
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save_path: Optional[str | PathLike[str]] = None,
    dpi: int = 300,
    return_figure: bool = False,
) -> Optional[Figure]:
    """Plot image counts and percentages across dataset partitions or splits."""
    validators.validate_type(summary, (list, tuple), "summary")
    if not summary:
        raise ValueError("summary must not be empty")

    labels = [str(row["split"]) for row in summary]
    counts = [int(row["images"]) for row in summary]
    ratios = [float(row.get("ratio_pct", 0.0)) for row in summary]

    fig, ax = plt.subplots(figsize=figsize or (8.5, 4.5))
    bars = ax.bar(labels, counts, color="#2E6B9E", edgecolor="#1E4A70", alpha=0.9)
    for bar, count, pct in zip(bars, counts, ratios):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts, default=1) * 0.02,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("Images")
    ax.set_title("Dataset Partition Distribution" if title is None else title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_ylim(0, max(counts, default=1) * 1.18)
    fig.tight_layout()
    return _finalize_figure(fig, show=show, save_path=save_path, dpi=dpi, return_figure=return_figure)


def curves(
    grouped_runs: Mapping[str, Any],
    *,
    metric: str | Sequence[str] = "auto",
    split: str = "train",
    band: bool = True,
    per_seed: bool = False,
    mosaic_marker: str | int | None = "auto",
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save_path: Optional[str | PathLike[str]] = None,
    dpi: int = 300,
    return_figure: bool = False,
    rows: Optional[int] = None,
    cols: Optional[int] = None,
    best_marker: bool = False,
) -> Optional[Figure]:
    """Plot training/validation curves for a single report or grouped runs.

    Supports plotting a single metric or multiple metrics separated into
    individual subplots (one metric per Axes) with optional layout controls
    and selected-checkpoint markers.
    """
    validators.validate_type(grouped_runs, Mapping, "grouped_runs")
    validators.validate_type(split, str, "split")
    validators.validate_type(band, bool, "band")
    validators.validate_type(per_seed, bool, "per_seed")
    validators.validate_type(best_marker, bool, "best_marker")
    if isinstance(mosaic_marker, bool) or (
        mosaic_marker is not None and not isinstance(mosaic_marker, (int, str))
    ):
        raise TypeError("mosaic_marker must be 'auto', an int epoch, or None")
    for dim_name, dim_val in (("rows", rows), ("cols", cols)):
        if dim_val is not None:
            if isinstance(dim_val, bool) or not isinstance(dim_val, int):
                raise TypeError(f"{dim_name} must be a positive int or None")
            if dim_val <= 0:
                raise ValueError(f"{dim_name} must be a positive int")

    if isinstance(metric, str):
        if not metric.strip():
            raise ValueError("metric must not be empty")
        metric_is_sequence = False
    elif isinstance(metric, (bytes, bytearray)) or not isinstance(metric, Sequence):
        raise TypeError("metric must be a string or a sequence of strings")
    else:
        if not metric:
            raise ValueError("metric must not be empty")
        seen_metrics: set[str] = set()
        for idx, item in enumerate(metric):
            if not isinstance(item, str):
                raise TypeError(f"metric[{idx}] must be a string, not {type(item).__name__}")
            if not item.strip():
                raise ValueError(f"metric[{idx}] must not be empty")
            if item == "auto":
                raise ValueError("'auto' is not allowed inside a metric sequence")
            if item in seen_metrics:
                raise ValueError(f"Duplicate metric in sequence: {item!r}")
            seen_metrics.add(item)
        metric_is_sequence = True

    groups = _normalize_curves_groups(grouped_runs)

    axes_set = {_infer_group_axis(group) for group in groups.values()}
    if len(axes_set) > 1:
        raise ValueError("Cannot plot epoch and step histories on the same axis")
    axis = next(iter(axes_set), "epoch")

    available_keys = _available_metric_keys(groups, per_seed=per_seed)
    if not metric_is_sequence:
        if metric == "auto":
            available_set = set(available_keys)
            chosen = next(
                (key for key in ("train/loss", "val/loss", "train/box_loss", "mAP50-95", "mAP50") if key in available_set),
                None,
            )
            if chosen is None:
                if not available_keys:
                    raise ValueError("No recorded metrics are available to plot")
                chosen = available_keys[0]
            metric_list = [chosen]
        else:
            metric_list = [metric]
    else:
        metric_list = list(metric)
        for m in metric_list:
            found = False
            for group in groups.values():
                if per_seed:
                    for run in group.get("runs") or []:
                        if _resolve_metric_key(run.get("history", {}), m, split) is not None:
                            found = True
                            break
                else:
                    if _resolve_metric_key(group.get("history_mean", {}), m, split) is not None:
                        found = True
                if found:
                    break
            if not found:
                raise ValueError(
                    f"Metric {m!r} not found in any group. Available metrics: {available_keys}"
                )

    n_panels = len(metric_list)
    if rows is None and cols is None:
        n_cols = min(2, n_panels)
        n_rows = math.ceil(n_panels / n_cols)
    elif rows is not None and cols is None:
        n_rows = rows
        n_cols = math.ceil(n_panels / n_rows)
    elif rows is None and cols is not None:
        n_cols = cols
        n_rows = math.ceil(n_panels / n_cols)
    else:
        if rows * cols < n_panels:
            raise ValueError(f"Grid ({rows}x{cols}) is too small for {n_panels} metrics")
        n_rows, n_cols = rows, cols

    default_figsize = (7.2, 4.5) if n_panels == 1 else (5.8 * n_cols, 4.2 * n_rows)
    fig, axes_grid = plt.subplots(n_rows, n_cols, figsize=figsize or default_figsize, squeeze=False)
    flat_axes = list(axes_grid.flat)
    for extra_ax in flat_axes[n_panels:]:
        fig.delaxes(extra_ax)

    group_colors: Optional[dict[str, Any]] = None
    if n_panels > 1:
        cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"])
        group_colors = {name: cycle[idx % len(cycle)] for idx, name in enumerate(groups.keys())}

    for panel_ax, metric_name in zip(flat_axes[:n_panels], metric_list):
        _plot_curves_panel(
            panel_ax,
            groups,
            metric_name=metric_name,
            split=split,
            axis=axis,
            band=band,
            per_seed=per_seed,
            mosaic_marker=mosaic_marker,
            best_marker=best_marker,
            group_colors=group_colors,
            warn_missing=metric_is_sequence,
            panel_title=title if n_panels == 1 else None,
        )

    if n_panels > 1 and title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    return _finalize_figure(fig, show=show, save_path=save_path, dpi=dpi, return_figure=return_figure)


def thresholds(
    audit_result: Mapping[str, Any],
    *,
    kind: str = "curves",
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save_path: Optional[str | PathLike[str]] = None,
    dpi: int = 300,
    return_figure: bool = False,
) -> Optional[Figure]:
    """Plot Precision/Recall/F1 curves or TP/FP stacked bars across thresholds."""
    validators.validate_type(audit_result, Mapping, "audit_result")
    validators.validate_type(kind, str, "kind")
    rows = audit_result.get("rows", [])
    if not rows:
        raise ValueError("audit_result['rows'] must not be empty")
    kind_key = kind.lower()
    if kind_key not in {"curves", "counts"}:
        raise ValueError("kind must be 'curves' or 'counts'")

    taus = [float(r["threshold"]) for r in rows]
    best_tau = audit_result.get("best_threshold")
    fig, ax = plt.subplots(figsize=figsize or (7.8, 4.6))

    if kind_key == "curves":
        ax.plot(taus, [r["precision"] for r in rows], marker="o", label="Precision")
        ax.plot(taus, [r["recall"] for r in rows], marker="s", label="Recall")
        ax.plot(taus, [r["f1"] for r in rows], marker="^", label="F1-Score")
        if best_tau is not None:
            ax.axvline(float(best_tau), color="#C0392B", linestyle="--", label=f"T* = {best_tau}")
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Score")
        ax.set_title("Precision / Recall / F1 vs Confidence Threshold" if title is None else title, pad=12)
    else:
        labels = [f"{t:.2f}" for t in taus]
        tps = [int(r["tp"]) for r in rows]
        fps = [int(r["fp"]) for r in rows]
        ax.bar(labels, tps, color="#27AE60", label="True Positives (TP)")
        ax.bar(labels, fps, bottom=tps, color="#E74C3C", label="False Positives (FP)")
        for idx, (tp, fp) in enumerate(zip(tps, fps)):
            ax.text(idx, tp + fp + max(tps, default=1) * 0.02, str(tp + fp), ha="center", va="bottom", fontsize=8)
        totals = [tp + fp for tp, fp in zip(tps, fps)]
        max_total = max(totals, default=1)
        ax.set_ylim(0, max(max_total * 1.20, max_total + 5))
        ax.set_ylabel("Pseudo-box Count")
        ax.set_title("Pseudo-box TP vs FP by Confidence Threshold" if title is None else title, pad=12)

    ax.set_xlabel("Confidence Threshold (tau)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _finalize_figure(fig, show=show, save_path=save_path, dpi=dpi, return_figure=return_figure)


def mining(
    mining_rows: Sequence[Mapping[str, Any]],
    *,
    kind: str = "counts",
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save_path: Optional[str | PathLike[str]] = None,
    dpi: int = 300,
    return_figure: bool = False,
) -> Optional[Figure]:
    """Plot positive/background image breakdown or confidence statistics across mining strategies."""
    validators.validate_type(mining_rows, (list, tuple), "mining_rows")
    validators.validate_type(kind, str, "kind")
    if not mining_rows:
        raise ValueError("mining_rows must not be empty")
    kind_key = kind.lower()
    if kind_key not in {"counts", "confidence"}:
        raise ValueError("kind must be 'counts' or 'confidence'")

    names = [str(r["strategy"]) for r in mining_rows]
    fig, ax = plt.subplots(figsize=figsize or (7.5, 4.5))

    if kind_key == "counts":
        pos = [int(r["positive_images"]) for r in mining_rows]
        neg = [int(r["background_images"]) for r in mining_rows]
        boxes = [int(r["boxes"]) for r in mining_rows]
        ax.bar(names, pos, color="#27AE60", label="Positive Images")
        ax.bar(names, neg, bottom=pos, color="#95A5A6", label="Background Images")
        for idx, (p, n, b) in enumerate(zip(pos, neg, boxes)):
            ax.text(idx, p + n + max(p + n, 1) * 0.02, f"{p + n}\n({b} boxes)", ha="center", va="bottom", fontsize=8)
        totals = [p + n for p, n in zip(pos, neg)]
        max_total = max(totals, default=1)
        ax.set_ylim(0, max(max_total * 1.25, max_total + 10))
        ax.set_ylabel("Selected Images")
        ax.set_title("Selected Images (Positive vs Background)" if title is None else title, pad=14)
    else:
        x = np.arange(len(names))
        width = 0.35
        means = [float(r["mean_conf"]) for r in mining_rows]
        medians = [float(r["median_conf"]) for r in mining_rows]
        ax.bar(x - width / 2, means, width, color="#2E86C1", label="Mean Confidence")
        ax.bar(x + width / 2, medians, width, color="#F39C12", label="Median Confidence")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_ylim(0.0, 1.15)
        ax.set_ylabel("Confidence Score")
        ax.set_title("Confidence Distribution by Mining Strategy" if title is None else title, pad=12)

    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _finalize_figure(fig, show=show, save_path=save_path, dpi=dpi, return_figure=return_figure)


def _normalize_bars_input(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> tuple[list[Mapping[str, Any]], bool, bool]:
    """Normalize rows sequence, aggregate_runs() result, or single report for bars()."""
    if isinstance(rows, (list, tuple)):
        if not rows:
            raise ValueError("rows must not be empty")
        for idx, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise TypeError(f"rows[{idx}] must be a mapping, not {type(row).__name__}")
        return list(rows), False, False
    if isinstance(rows, Mapping):
        if "table" in rows and isinstance(rows["table"], (list, tuple)) and "groups" in rows:
            table_rows = list(rows["table"])
            if not table_rows:
                raise ValueError("rows['table'] must not be empty")
            return table_rows, True, True
        if (
            "best_metrics" in rows
            and isinstance(rows["best_metrics"], Mapping)
            and "history" in rows
            and isinstance(rows["history"], Mapping)
            and not _is_group_mapping(rows)
        ):
            row: dict[str, Any] = {"strategy": _report_label(rows)}
            for k, v in rows["best_metrics"].items():
                if _is_finite_number(v):
                    row[str(k)] = float(v)
            return [row], True, False
        raise TypeError(
            "bars() accepts a sequence of row mappings, a single report, or an "
            "aggregate_runs() result; pass raw model mappings through "
            "reports.aggregate_runs(...) first"
        )
    raise TypeError(
        "rows must be a sequence of row mappings, a single report, or an aggregate_runs() result"
    )


def _available_bar_metrics(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    meta_keys = {
        "strategy",
        "code",
        "seeds",
        "time_mean_s",
        "time_std_s",
        "time_n_valid",
        "best_epoch_mean",
    }
    found: set[str] = set()
    for row in rows:
        for key, value in row.items():
            if key in meta_keys or key.endswith("_std") or key.endswith("_n_valid"):
                continue
            if _is_finite_number(value):
                found.add(key[:-5] if key.endswith("_mean") else key)
    return sorted(found)


def bars(
    rows: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    metrics: Sequence[str] = ("mAP50-95",),
    error_bars: bool = True,
    show_values: Optional[bool] = None,
    title: Optional[str] = None,
    figsize: Optional[tuple[float, float]] = None,
    show: bool = True,
    save_path: Optional[str | PathLike[str]] = None,
    dpi: int = 300,
    return_figure: bool = False,
) -> Optional[Figure]:
    """Plot single-metric bars with optional std error bars or multi-metric grouped bars.

    Accepts a sequence of summary row dicts, an ``aggregate_runs()`` result, or a
    single loaded report.
    """
    validators.validate_type(metrics, (list, tuple), "metrics")
    validators.validate_type(error_bars, bool, "error_bars")
    if show_values is not None:
        validators.validate_type(show_values, bool, "show_values")
    if not metrics:
        raise ValueError("metrics must not be empty")
    for idx, m in enumerate(metrics):
        if not isinstance(m, str) or not m.strip():
            raise ValueError(f"metrics[{idx}] must be a non-empty string")

    norm_rows, is_new_input, is_aggregate = _normalize_bars_input(rows)

    if is_new_input:
        has_any_requested = any(
            _is_finite_number(r.get(f"{m}_mean", r.get(m)))
            for r in norm_rows
            for m in metrics
        )
        if not has_any_requested:
            available = _available_bar_metrics(norm_rows)
            hint = (
                " Pass metric_names=... to reports.aggregate_runs(...) to include additional metrics."
                if is_aggregate
                else ""
            )
            raise ValueError(
                f"None of the requested metrics {list(metrics)!r} are available. "
                f"Available metrics: {available}.{hint}"
            )

    labels = [str(r.get("strategy", r.get("code", f"item_{i}"))) for i, r in enumerate(norm_rows)]
    fig, ax = plt.subplots(figsize=figsize or (8.5, 4.6))
    x = np.arange(len(labels))
    width = 0.72 / len(metrics)
    render_values = (
        show_values
        if show_values is not None
        else (len(metrics) == 1 and len(labels) <= 15)
    )

    for idx, metric in enumerate(metrics):
        offset = (idx - (len(metrics) - 1) / 2.0) * width
        vals = np.asarray([
            r.get(f"{metric}_mean", r.get(metric)) for r in norm_rows
        ], dtype=np.float64)
        deviations = np.asarray([r.get(f"{metric}_std") for r in norm_rows], dtype=np.float64)
        stds = deviations if error_bars and np.any(np.isfinite(deviations)) else None

        bars_items = ax.bar(x + offset, vals, width, yerr=stds, capsize=4 if stds is not None else 0, label=metric)
        if render_values:
            for bar, val in zip(bars_items, vals):
                rotation = 90 if width < 0.22 else 0
                fontsize = max(6, min(8, int(width * 45))) if width < 0.22 else 8
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.012 if np.isfinite(val) else 0.012,
                    f"{val:.4f}" if np.isfinite(val) else "N/A",
                    ha="center",
                    va="bottom",
                    rotation=rotation,
                    fontsize=fontsize,
                )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    finite_values = [r.get(f"{m}_mean", r.get(m)) for r in norm_rows for m in metrics]
    max_val = max((float(value) for value in finite_values if isinstance(value, (int, float)) and np.isfinite(value)), default=1.0)

    top_y = max(
        1.15 if render_values else 1.05,
        max_val * (1.15 if render_values else 1.08) if max_val > 1.0 else (1.12 if render_values else 1.05),
    )
    ax.set_ylim(0.0, top_y)
    ax.set_ylabel("Score")
    ax.set_title("Model Benchmark Comparison" if title is None else title, pad=12)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if len(metrics) > 1:
        ax.legend(fontsize=8)
    fig.tight_layout()
    return _finalize_figure(fig, show=show, save_path=save_path, dpi=dpi, return_figure=return_figure)


__all__ = [
    "partitions",
    "curves",
    "thresholds",
    "mining",
    "bars",
]

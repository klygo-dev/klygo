"""Stage 6: Load real SuperGradients TensorBoard events via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    resume_info = files.load(BASE_ROOT / "runs" / "resume_result.json", verbose=False)
    run_dir = files.path(resume_info["run_dir"])
    report = reports.load(run_dir, format="super_gradients")
    assert report["best_metrics"], "Expected non-empty best_metrics from SuperGradients events"

    table = utils.tabulate(report["best_metrics"], title="SuperGradients YOLO-NAS S · Selected Record", show=False)
    assert table.row_count >= 1

    numeric_keys = [
        k for k, v in report["best_metrics"].items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    plot_metrics = [k for k in ("mAP50-95", "mAP50", "train/loss", "val/loss") if k in report["history"]]
    if not plot_metrics:
        plot_metrics = numeric_keys[:2]

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=plot_metrics[:2],
        cols=min(2, len(plot_metrics[:2])),
        best_marker=True,
        show=False,
        save_path=curves_path,
    )
    graphics.bars(
        report,
        metrics=tuple(plot_metrics[:2]),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "super_gradients",
        "axis": report["config"]["axis"],
        "best_step": report["config"].get("best_step"),
        "best_metrics": report["best_metrics"],
        "curves_png": str(curves_path),
        "bars_png": str(bars_path),
    }
    files.save(BASE_ROOT / "runs" / "report_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

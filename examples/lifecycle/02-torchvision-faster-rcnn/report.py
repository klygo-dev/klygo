"""Stage 6: Load real training/resumed logs via reports.load, tabulate, curves, and bars."""

import json

import matplotlib
matplotlib.use("Agg")

from klygo import files, graphics, media, reports, utils

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    report = reports.load(TRAIN_OUTPUT, format="torch")
    raw_csv = files.load(TRAIN_OUTPUT / "results.csv", verbose=False)

    assert report["history"]["epoch"] == [1, 2], f"Unexpected epochs: {report['history']['epoch']}"
    assert len(raw_csv) == 2
    assert report["best_epoch"] in (1, 2)
    assert "train/loss" in report["best_metrics"]

    table = utils.tabulate(report["best_metrics"], title="Faster R-CNN · Selected Record", show=False)
    assert table.row_count >= 1

    curves_path = BASE_ROOT / "runs" / "report_curves.png"
    bars_path = BASE_ROOT / "runs" / "report_bars.png"
    graphics.curves(
        report,
        metric=["train/loss", "train/loss_classifier"],
        cols=2,
        best_marker=True,
        show=False,
        save_path=curves_path,
    )
    graphics.bars(
        report,
        metrics=("train/loss",),
        show=False,
        save_path=bars_path,
    )

    assert media.to_pil(media.load(curves_path)[0]).size[0] > 0
    assert media.to_pil(media.load(bars_path)[0]).size[0] > 0

    summary = {
        "format": "torch",
        "axis": report["config"]["axis"],
        "epochs": report["history"]["epoch"],
        "best_epoch": report["best_epoch"],
        "best_metrics": report["best_metrics"],
        "curves_png": str(curves_path),
        "bars_png": str(bars_path),
    }
    files.save(BASE_ROOT / "runs" / "report_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

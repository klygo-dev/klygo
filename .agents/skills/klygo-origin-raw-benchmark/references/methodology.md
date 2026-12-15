# Methodology Reference

All parameters and definitions follow [`benchmarks/origin_raw/STANDARD.md`](../../../../benchmarks/origin_raw/STANDARD.md).

## Two Compared Paths
- **Origin:** Direct native calls (`input -> native preprocessing -> shared model -> native postprocessing -> native output`), never calling `klygo.Detector.predict()` or any Klygo Input Hook.
- **Raw:** Same input -> `detector.predict([img], mode="raw", verbose=False)` -> same shared model -> native output.

## COCO15 Dataset Preparation
1. Obtain official COCO `instances_val2017.json`.
2. Build frozen manifest with `--build-manifest --annotations-json ... --manifest benchmarks/origin_raw/datasets/coco15/manifest.json`.
3. Every run verifies all 15 JPEG SHA-256 checksums against `manifest.json` before warmup/timing.

## Measurement Rules
- Batch `1` per timed call, alternating `Origin->Raw` and `Raw->Origin` per repeat, balanced start order across models.
- Never include loading, downloads, env installation, parity validation, logging, or profiling in timed sections.
- Resume only at completed repeat boundaries with identical commit and config.

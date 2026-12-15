# Validation Policy Reference

Follows [`benchmarks/origin_raw/STANDARD.md`](../../../../benchmarks/origin_raw/STANDARD.md).

- Run content-level output parity (`validation.check_output_parity`) across all 15 COCO15 images outside timing before starting warmup/measurement.
- Check output count, shape, dtype, class IDs/labels, box coordinates, and scores (including empty detections) against fixed per-dtype tolerances in `STANDARD.md`.
- Verify `detector._predict_config` and prompt state are not mutated across runs.
- Any parity or immutability failure marks `status="INVALID"` (`classification=null`) and aborts timing for that configuration.
- Status (`VALID`, `INVALID`, `INCONCLUSIVE`, `SKIPPED`, `ERROR`) is strictly orthogonal to overhead classification.

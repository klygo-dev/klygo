---
name: klygo-origin-raw-benchmark
description: Execute, resume, validate, and report the independent Origin-vs-Raw Standard v1 overhead benchmark across Klygo's 13 representative detector backends without touching LV1/LV2/LV3 or models.benchmark().
---

# Klygo Origin vs Raw Standard v1 Skill

Use this skill when running or auditing the standalone **Origin vs Raw** diagnostic benchmark defined in [`benchmarks/origin_raw/STANDARD.md`](../../../benchmarks/origin_raw/STANDARD.md).

> **Single Source of Truth:** All exact numeric thresholds, warmup/repeat counts, parity tolerances, and status rules live in `benchmarks/origin_raw/STANDARD.md`. Never duplicate or override them here.

## Workflow

1. **Prepare COCO15 & Environments** — See [`references/methodology.md`](references/methodology.md) and [`references/runtime-policy.md`](references/runtime-policy.md).
2. **Verify Runtime FP16 & Output Parity** — See [`references/validation-policy.md`](references/validation-policy.md). Never silently fall back from `float16` to `float32`.
3. **Run Wave-by-Wave with `--resume`** (recommended on Colab/remote GPUs to guard against disconnects):
   - Wave 1: `ultralytics/yolov8n`, `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn`, `huggingface/detr-resnet-50`
   - Wave 2: `torch/tiny-yolov2-voc`, `keras/tiny-yolov2-voc`, `keras-hub/dfine-nano-coco`, `keras-cv/yolo-v8-m-pascalvoc`
   - Wave 3: `tensorflow/ssd-mobilenet-v2-320-coco`, `rfdetr/nano`, `detectron2/faster-rcnn-r50-fpn`
   - Wave 4: `mmdet/rtmdet-tiny`, `paddledetection/ppyoloe-plus-s-coco`, `super-gradients/yolo-nas-s`
4. **Confirmation, Profiling & Reporting** — See [`references/reporting-policy.md`](references/reporting-policy.md). Preserve both initial and confirmation results; do not cherry-pick or drop unfavorable runs.

# Klygo Runtime Compatibility Matrix

## Coverage Summary

- **Verified Native-Supported Coverage:** `219 / 219` (**100.0%**)
- **Total Cases:** 318
- **Breakdown:** `PASS=219`, `FAIL=0`, `MISSING=0`, `MISMATCH=0`, `UNSUPPORTED=24`, `REVIEW=0`, `SKIP=72`, `ENV_ERROR=0`, `OOM=2`, `TIMEOUT=1`, `UNKNOWN=0`

## Runtime Matrix (Device × Dtype × Policy)

| Model ID | Default | CPU FP32 | CPU BF16 | CUDA FP32 | CUDA FP16 | CUDA BF16 | Mixed FP16 / dmap |
|---|---|---|---|---|---|---|---|
| `detectron2/faster-rcnn-r50-fpn` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | - |
| `huggingface/detr-resnet-50` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `huggingface/florence-2-base` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `huggingface/grounding-dino-tiny` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `huggingface/locate-anything-3b` | `OOM` | `UNSUPPORTED` | `UNSUPPORTED` | `OOM` | `PASS` | `PASS` | `PASS` |
| `keras-cv/yolo-v8-m-pascalvoc` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras-hub/dfine-nano-coco` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `keras-hub/retinanet-resnet50-fpn-coco` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras/tiny-yolov2-voc` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `mmdet/rtmdet-tiny` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `UNSUPPORTED` | `UNSUPPORTED` | - |
| `paddledetection/ppyoloe-plus-s-coco` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | - |
| `rfdetr/nano` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | - |
| `super-gradients/yolo-nas-s` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | - |
| `tensorflow/ssd-mobilenet-v2-320-coco` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `UNSUPPORTED` | `UNSUPPORTED` | - |
| `torch/tiny-yolov2-voc` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | - |
| `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | - |
| `ultralytics/yolov8n` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | - |
| `ultralytics/yolov8s-worldv2` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | - |

## Modes & Execution Matrix

| Model ID | Managed | Native | Hybrid | Raw | Batch=2 | Stream | Packed |
|---|---|---|---|---|---|---|---|
| `detectron2/faster-rcnn-r50-fpn` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `huggingface/detr-resnet-50` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `huggingface/florence-2-base` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `huggingface/grounding-dino-tiny` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `huggingface/locate-anything-3b` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras-cv/yolo-v8-m-pascalvoc` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras-hub/dfine-nano-coco` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras-hub/retinanet-resnet50-fpn-coco` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras/tiny-yolov2-voc` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `mmdet/rtmdet-tiny` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `paddledetection/ppyoloe-plus-s-coco` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `rfdetr/nano` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `super-gradients/yolo-nas-s` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `tensorflow/ssd-mobilenet-v2-320-coco` | `PASS` | `PASS` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` |
| `torch/tiny-yolov2-voc` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `ultralytics/yolov8n` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `ultralytics/yolov8s-worldv2` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |

## Detected Issues & Blockers

| Model ID | Case ID | Status | Origin | Klygo | Reason / Error |
|---|---|---|---|---|---|
| `huggingface/locate-anything-3b` | `runtime:default` | `OOM` | `OOM` | `OOM` | Worker killed by OS OOM-killer (exit code -9) |
| `huggingface/locate-anything-3b` | `runtime:cuda+float32` | `OOM` | `OOM` | `OOM` | Worker killed by OS OOM-killer (exit code -9) |
| `keras-hub/retinanet-resnet50-fpn-coco` | `engine:tensorflow+default` | `TIMEOUT` | `TIMEOUT` | `TIMEOUT` | TimeoutExpired |

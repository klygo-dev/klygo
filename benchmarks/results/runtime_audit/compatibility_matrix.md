# Klygo Runtime Compatibility Matrix

## Coverage Summary

- **Verified Native-Supported Coverage:** `209 / 211` (**99.05%**)
- **Total Cases:** 318
- **Breakdown:** `PASS=209`, `FAIL=2`, `MISSING=0`, `MISMATCH=0`, `UNSUPPORTED=20`, `REVIEW=0`, `SKIP=72`, `ENV_ERROR=14`, `OOM=0`, `TIMEOUT=1`, `UNKNOWN=0`

## Runtime Matrix (Device × Dtype × Policy)

| Model ID | Default | CPU FP32 | CPU BF16 | CUDA FP32 | CUDA FP16 | CUDA BF16 | Mixed FP16 / dmap |
|---|---|---|---|---|---|---|---|
| `detectron2/faster-rcnn-r50-fpn` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | - |
| `huggingface/detr-resnet-50` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `huggingface/florence-2-base` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `huggingface/grounding-dino-tiny` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `huggingface/locate-anything-3b` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` |
| `keras-cv/yolo-v8-m-pascalvoc` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras-hub/dfine-nano-coco` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `keras-hub/retinanet-resnet50-fpn-coco` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` |
| `keras/tiny-yolov2-voc` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` | `PASS` | `UNSUPPORTED` | `PASS` |
| `mmdet/rtmdet-tiny` | `PASS` | `PASS` | `FAIL` | `PASS` | `FAIL` | `UNSUPPORTED` | - |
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
| `huggingface/locate-anything-3b` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` |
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
| `huggingface/locate-anything-3b` | `runtime:default` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `runtime:cpu+float32` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `runtime:cpu+bfloat16` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `runtime:cuda+float32` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `runtime:cuda+float16` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `runtime:cuda+bfloat16` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `device_map:auto` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `mode:managed` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `mode:native` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `mode:hybrid` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `mode:raw` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `exec:batch2` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `exec:stream` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `huggingface/locate-anything-3b` | `exec:packed` | `ENV_ERROR` | `ENV_ERROR` | `ENV_ERROR` | [CORE_DEPENDENCY_CONFLICT] Core dependency conflict in 'locate-anything': Using Python 3.11.8 environment at: /root/.klygo/environments/locate-anything Checked 73 packages in 3ms F |
| `keras-hub/retinanet-resnet50-fpn-coco` | `engine:tensorflow+default` | `TIMEOUT` | `TIMEOUT` | `TIMEOUT` | TimeoutExpired |
| `mmdet/rtmdet-tiny` | `runtime:cpu+bfloat16` | `FAIL` | `SUPPORTED` | `ERROR` | RuntimeError: expected scalar type Float but found BFloat16 |
| `mmdet/rtmdet-tiny` | `runtime:cuda+float16` | `FAIL` | `SUPPORTED` | `ERROR` | RuntimeError: expected scalar type Float but found Half |

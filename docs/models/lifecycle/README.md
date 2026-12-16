# Klygo Model Lifecycle Guides

End-to-end environment provisioning, inference, native training, fresh-process resume, checkpoint reload, training report analysis, and short benchmark guides for every registered detector class.

Each class runs in its own isolated environment root under `artifacts/lifecycle/<slug>/` using the corresponding profile from `klygo/environments/profiles.toml`.

## Class Queue & Verification Status

| # | Class | Profile | Representative Model ID | Variants | Report Format | Guide | Status |
|---:|---|---|---|---:|---|---|---|
| 01 | `TorchTinyYOLOV2Detect` | `torch` | `torch/tiny-yolov2-voc` | 1 | `torch` | [01-torch-tiny-yolov2.md](01-torch-tiny-yolov2.md) | `PASS` |
| 02 | `FasterRCNNDetect` | `torchvision` | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | 3 | `torch` | [02-torchvision-faster-rcnn.md](02-torchvision-faster-rcnn.md) | `PASS` |
| 03 | `YOLODetect` | `ultralytics` | `ultralytics/yolo11n` | 17 | `yolo` | [03-ultralytics-yolo.md](03-ultralytics-yolo.md) | `PASS` |
| 04 | `YOLOWorldDetect` | `ultralytics` | `ultralytics/yolov8s-worldv2` | 8 | `yolo` | [04-ultralytics-yolo-world.md](04-ultralytics-yolo-world.md) | `PASS` |
| 05 | `DETRDetect` | `transformers` | `huggingface/detr-resnet-50` | 4 | `transformers` | [05-transformers-detr.md](05-transformers-detr.md) | `PASS` |
| 06 | `GroundingDinoDetect` | `transformers` | `huggingface/grounding-dino-base` | 2 | N/A | - | `SKIPPED` (open-vocab) |
| 07 | `KerasTinyYOLOV2Detect` | `keras` | `keras/tiny-yolov2-voc` | 1 | `keras` | [07-keras-tiny-yolov2.md](07-keras-tiny-yolov2.md) | `PASS` |
| 08 | `KerasCVYOLOV8Detect` | `keras-cv` | `keras-cv/yolo-v8-m-pascalvoc` | 1 | `keras` | [08-keras-cv-yolov8.md](08-keras-cv-yolov8.md) | `PASS` |
| 09 | `KerasHubRetinaNetDetect` | `keras-hub` | `keras-hub/retinanet-resnet50-fpn-coco` | 2 | `keras` | [09-keras-hub-retinanet.md](09-keras-hub-retinanet.md) | `PASS` |
| 10 | `DFineDetect` | `keras-hub` | `keras-hub/dfine-nano-coco` | 5 | `keras` | [10-keras-hub-dfine.md](10-keras-hub-dfine.md) | `PASS` |
| 11 | `RFDETRDetect` | `rfdetr` | `rfdetr/nano` | 5 | `rfdetr` | [11-rfdetr.md](11-rfdetr.md) | `PASS` |
| 12 | `Detectron2FasterRCNNDetect` | `detectron2` | `detectron2/faster-rcnn-r50-fpn` | 3 | `detectron2` | [12-detectron2-faster-rcnn.md](12-detectron2-faster-rcnn.md) | `PASS` |
| 13 | `MMDetRTMDetDetect` | `mmdet` | `mmdet/rtmdet-tiny` | 5 | `mmdet` | [13-mmdet-rtmdet.md](13-mmdet-rtmdet.md) | `PASS` |
| 14 | `PaddlePPYOLOEDetect` | `paddle` | `paddledetection/ppyoloe-plus-s-coco` | 4 | `paddledet` | [14-paddle-ppyoloe.md](14-paddle-ppyoloe.md) | `PASS` |
| 15 | `SuperGradientsYOLONASDetect` | `super-gradients` | `super-gradients/yolo-nas-s` | 3 | `super_gradients` | [15-super-gradients-yolo-nas.md](15-super-gradients-yolo-nas.md) | `PASS` |
| 16 | `TensorFlowSSDMobileNetV2Detect` | `tensorflow` | `tensorflow/ssd-mobilenet-v2-320-coco` | 4 | `tensorflow` | [16-tensorflow-ssd-mobilenet-v2.md](16-tensorflow-ssd-mobilenet-v2.md) | `PASS` |
| 17 | `Florence2Detect` | `florence2` | `huggingface/florence-2-base` | 2 | N/A | - | `SKIPPED` (open-vocab) |
| 18 | `LocateAnythingDetect` | `locate-anything` | `huggingface/locate-anything-3b` | 1 | N/A | - | `SKIPPED` (open-vocab) |

## Evidence Matrices

- [Environment Matrix](../../../benchmarks/results/lifecycle/environment_matrix.md)
- [Lifecycle Matrix](../../../benchmarks/results/lifecycle/lifecycle_matrix.md)
- [Raw Results JSON](../../../benchmarks/results/lifecycle/results.json)
- [Raw Results CSV](../../../benchmarks/results/lifecycle/results.csv)

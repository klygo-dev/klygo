# Klygo Model Lifecycle Matrix

Baseline SHA: `4be458b` (`improvements_and_optimization`).

| # | Class | Profile | Model ID | Variants | Env | Inference | Train | Resume | Reload | Report | Benchmark | Status | Guide |
|---:|---|---|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 01 | `TorchTinyYOLOV2Detect` | `torch` | `torch/tiny-yolov2-voc` | 1/1 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [01-torch-tiny-yolov2.md](../../../docs/models/lifecycle/01-torch-tiny-yolov2.md) |
| 02 | `FasterRCNNDetect` | `torchvision` | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | 3/3 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [02-torchvision-faster-rcnn.md](../../../docs/models/lifecycle/02-torchvision-faster-rcnn.md) |
| 03 | `YOLODetect` | `ultralytics` | `ultralytics/yolo11n` | 17/17 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [03-ultralytics-yolo.md](../../../docs/models/lifecycle/03-ultralytics-yolo.md) |
| 04 | `YOLOWorldDetect` | `ultralytics` | `ultralytics/yolov8s-worldv2` | 8/8 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [04-ultralytics-yolo-world.md](../../../docs/models/lifecycle/04-ultralytics-yolo-world.md) |
| 05 | `DETRDetect` | `transformers` | `huggingface/detr-resnet-50` | 4/4 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [05-transformers-detr.md](../../../docs/models/lifecycle/05-transformers-detr.md) |
| 06 | `GroundingDinoDetect` | `transformers` | `huggingface/grounding-dino-base` | 0/2 | `SKIPPED` | `SKIPPED` | `N/A` | `N/A` | `SKIPPED` | `N/A` | `SKIPPED` | `SKIPPED` (open-vocab) | - |
| 07 | `KerasTinyYOLOV2Detect` | `keras` | `keras/tiny-yolov2-voc` | 1/1 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [07-keras-tiny-yolov2.md](../../../docs/models/lifecycle/07-keras-tiny-yolov2.md) |
| 08 | `KerasCVYOLOV8Detect` | `keras-cv` | `keras-cv/yolo-v8-m-pascalvoc` | 1/1 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [08-keras-cv-yolov8.md](../../../docs/models/lifecycle/08-keras-cv-yolov8.md) |
| 09 | `KerasHubRetinaNetDetect` | `keras-hub` | `keras-hub/retinanet-resnet50-fpn-coco` | 2/2 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [09-keras-hub-retinanet.md](../../../docs/models/lifecycle/09-keras-hub-retinanet.md) |
| 10 | `DFineDetect` | `keras-hub` | `keras-hub/dfine-nano-coco` | 5/5 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [10-keras-hub-dfine.md](../../../docs/models/lifecycle/10-keras-hub-dfine.md) |
| 11 | `RFDETRDetect` | `rfdetr` | `rfdetr/nano` | 5/5 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [11-rfdetr.md](../../../docs/models/lifecycle/11-rfdetr.md) |
| 12 | `Detectron2FasterRCNNDetect` | `detectron2` | `detectron2/faster-rcnn-r50-fpn` | 3/3 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [12-detectron2-faster-rcnn.md](../../../docs/models/lifecycle/12-detectron2-faster-rcnn.md) |
| 13 | `MMDetRTMDetDetect` | `mmdet` | `mmdet/rtmdet-tiny` | 5/5 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [13-mmdet-rtmdet.md](../../../docs/models/lifecycle/13-mmdet-rtmdet.md) |
| 14 | `PaddlePPYOLOEDetect` | `paddle` | `paddledetection/ppyoloe-plus-s-coco` | 4/4 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [14-paddle-ppyoloe.md](../../../docs/models/lifecycle/14-paddle-ppyoloe.md) |
| 15 | `SuperGradientsYOLONASDetect` | `super-gradients` | `super-gradients/yolo-nas-s` | 3/3 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [15-super-gradients-yolo-nas.md](../../../docs/models/lifecycle/15-super-gradients-yolo-nas.md) |
| 16 | `TensorFlowSSDMobileNetV2Detect` | `tensorflow` | `tensorflow/ssd-mobilenet-v2-320-coco` | 4/4 | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` (10/10) | [16-tensorflow-ssd-mobilenet-v2.md](../../../docs/models/lifecycle/16-tensorflow-ssd-mobilenet-v2.md) |
| 17 | `Florence2Detect` | `florence2` | `huggingface/florence-2-base` | 0/2 | `SKIPPED` | `SKIPPED` | `N/A` | `N/A` | `SKIPPED` | `N/A` | `SKIPPED` | `SKIPPED` (open-vocab) | - |
| 18 | `LocateAnythingDetect` | `locate-anything` | `huggingface/locate-anything-3b` | 0/1 | `SKIPPED` | `SKIPPED` | `N/A` | `N/A` | `SKIPPED` | `N/A` | `SKIPPED` | `SKIPPED` (open-vocab) | - |

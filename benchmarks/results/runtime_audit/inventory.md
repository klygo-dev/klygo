# Klygo Model Registry Inventory

Total concrete models: **71** across **18** detector classes.

| Detector Class | Model ID | Backend | Profile | Device Map | Keras | Prompt |
|---|---|---|---|---|---|---|
| `DETRDetect` | `huggingface/detr-resnet-101` | Hugging Face | `transformers` | True | False | - |
| `DETRDetect` | `huggingface/detr-resnet-101-dc5` | Hugging Face | `transformers` | True | False | - |
| `DETRDetect` | `huggingface/detr-resnet-50` | Hugging Face | `transformers` | True | False | - |
| `DETRDetect` | `huggingface/detr-resnet-50-dc5` | Hugging Face | `transformers` | True | False | - |
| `DFineDetect` | `keras-hub/dfine-large-coco` | Keras | `keras-hub` | False | True | - |
| `DFineDetect` | `keras-hub/dfine-medium-coco` | Keras | `keras-hub` | False | True | - |
| `DFineDetect` | `keras-hub/dfine-nano-coco` | Keras | `keras-hub` | False | True | - |
| `DFineDetect` | `keras-hub/dfine-small-coco` | Keras | `keras-hub` | False | True | - |
| `DFineDetect` | `keras-hub/dfine-xlarge-coco` | Keras | `keras-hub` | False | True | - |
| `Detectron2FasterRCNNDetect` | `detectron2/faster-rcnn-r101-fpn` | Detectron2 | `detectron2` | False | False | - |
| `Detectron2FasterRCNNDetect` | `detectron2/faster-rcnn-r50-fpn` | Detectron2 | `detectron2` | False | False | - |
| `Detectron2FasterRCNNDetect` | `detectron2/faster-rcnn-x101-fpn` | Detectron2 | `detectron2` | False | False | - |
| `FasterRCNNDetect` | `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn` | Torchvision | `torchvision` | False | False | - |
| `FasterRCNNDetect` | `torchvision/faster-rcnn-mobilenet-v3-large-fpn` | Torchvision | `torchvision` | False | False | - |
| `FasterRCNNDetect` | `torchvision/faster-rcnn-resnet50-fpn-v2` | Torchvision | `torchvision` | False | False | - |
| `Florence2Detect` | `huggingface/florence-2-base` | Hugging Face | `florence2` | True | False | <OD> |
| `Florence2Detect` | `huggingface/florence-2-large` | Hugging Face | `florence2` | True | False | <OD> |
| `GroundingDinoDetect` | `huggingface/grounding-dino-base` | Hugging Face | `transformers` | True | False | ['person', 'car'] |
| `GroundingDinoDetect` | `huggingface/grounding-dino-tiny` | Hugging Face | `transformers` | True | False | ['person', 'car'] |
| `KerasCVYOLOV8Detect` | `keras-cv/yolo-v8-m-pascalvoc` | Keras | `keras-cv` | False | True | - |
| `KerasHubRetinaNetDetect` | `keras-hub/retinanet-resnet50-fpn-coco` | Keras | `keras-hub` | False | True | - |
| `KerasHubRetinaNetDetect` | `keras-hub/retinanet-resnet50-fpn-v2-coco` | Keras | `keras-hub` | False | True | - |
| `KerasTinyYOLOV2Detect` | `keras/tiny-yolov2-voc` | Keras | `keras` | False | True | - |
| `LocateAnythingDetect` | `huggingface/locate-anything-3b` | Hugging Face | `locate-anything` | True | False | ['person'] |
| `MMDetRTMDetDetect` | `mmdet/rtmdet-l` | MMDetection | `mmdet` | False | False | - |
| `MMDetRTMDetDetect` | `mmdet/rtmdet-m` | MMDetection | `mmdet` | False | False | - |
| `MMDetRTMDetDetect` | `mmdet/rtmdet-s` | MMDetection | `mmdet` | False | False | - |
| `MMDetRTMDetDetect` | `mmdet/rtmdet-tiny` | MMDetection | `mmdet` | False | False | - |
| `MMDetRTMDetDetect` | `mmdet/rtmdet-x` | MMDetection | `mmdet` | False | False | - |
| `PaddlePPYOLOEDetect` | `paddledetection/ppyoloe-plus-l-coco` | PaddleDetection | `paddle` | False | False | - |
| `PaddlePPYOLOEDetect` | `paddledetection/ppyoloe-plus-m-coco` | PaddleDetection | `paddle` | False | False | - |
| `PaddlePPYOLOEDetect` | `paddledetection/ppyoloe-plus-s-coco` | PaddleDetection | `paddle` | False | False | - |
| `PaddlePPYOLOEDetect` | `paddledetection/ppyoloe-plus-x-coco` | PaddleDetection | `paddle` | False | False | - |
| `RFDETRDetect` | `rfdetr/base` | RF-DETR | `rfdetr` | False | False | - |
| `RFDETRDetect` | `rfdetr/large` | RF-DETR | `rfdetr` | False | False | - |
| `RFDETRDetect` | `rfdetr/medium` | RF-DETR | `rfdetr` | False | False | - |
| `RFDETRDetect` | `rfdetr/nano` | RF-DETR | `rfdetr` | False | False | - |
| `RFDETRDetect` | `rfdetr/small` | RF-DETR | `rfdetr` | False | False | - |
| `SuperGradientsYOLONASDetect` | `super-gradients/yolo-nas-l` | SuperGradients | `super-gradients` | False | False | - |
| `SuperGradientsYOLONASDetect` | `super-gradients/yolo-nas-m` | SuperGradients | `super-gradients` | False | False | - |
| `SuperGradientsYOLONASDetect` | `super-gradients/yolo-nas-s` | SuperGradients | `super-gradients` | False | False | - |
| `TensorFlowSSDMobileNetV2Detect` | `tensorflow/ssd-mobilenet-v1-fpn-640-coco` | TensorFlow | `tensorflow` | False | False | - |
| `TensorFlowSSDMobileNetV2Detect` | `tensorflow/ssd-mobilenet-v2-320-coco` | TensorFlow | `tensorflow` | False | False | - |
| `TensorFlowSSDMobileNetV2Detect` | `tensorflow/ssd-mobilenet-v2-fpnlite-320-coco` | TensorFlow | `tensorflow` | False | False | - |
| `TensorFlowSSDMobileNetV2Detect` | `tensorflow/ssd-mobilenet-v2-fpnlite-640-coco` | TensorFlow | `tensorflow` | False | False | - |
| `TorchTinyYOLOV2Detect` | `torch/tiny-yolov2-voc` | PyTorch | `torch` | False | False | - |
| `YOLODetect` | `ultralytics/rtdetr-l` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/rtdetr-x` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo11l` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo11m` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo11n` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo11s` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo11x` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo26l` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo26m` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo26n` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo26s` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolo26x` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolov8l` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolov8m` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolov8n` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolov8s` | Ultralytics | `ultralytics` | False | False | - |
| `YOLODetect` | `ultralytics/yolov8x` | Ultralytics | `ultralytics` | False | False | - |
| `YOLOWorldDetect` | `ultralytics/yolov8l-world` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8l-worldv2` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8m-world` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8m-worldv2` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8s-world` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8s-worldv2` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8x-world` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |
| `YOLOWorldDetect` | `ultralytics/yolov8x-worldv2` | Ultralytics | `ultralytics` | False | False | ['person', 'car'] |

# Klygo Lifecycle Environment Matrix

| Profile | Python | Backend | OS / Device | Install | Check | Reuse | Repair | Core Sync | Cleanup | Classes Using Profile | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `torch` | `3.11` | `PyTorch` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `TorchTinyYOLOV2Detect` (01) | `PASS` |
| `torchvision` | `3.11` | `Torchvision` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `FasterRCNNDetect` (02) | `PASS` |
| `ultralytics` | `3.11` | `Ultralytics` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `YOLODetect` (03: PASS), `YOLOWorldDetect` (04: PASS) | `PASS` |
| `transformers` | `3.11` | `Hugging Face` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `DETRDetect` (05: PASS), `GroundingDinoDetect` (06: SKIPPED open-vocab) | `PASS` |
| `keras` | `3.11` | `Keras` | Linux 6.6 / Tesla T4 (`cuda:0`, `keras-torch`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `KerasTinyYOLOV2Detect` (07: PASS) | `PASS` |
| `keras-cv` | `3.11` | `Keras` | Linux 6.6 / Tesla T4 (`cuda:0`, `keras-torch`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `KerasCVYOLOV8Detect` (08: PASS) | `PASS` |
| `keras-hub` | `3.11` | `Keras` | Linux 6.6 / Tesla T4 (`cuda:0`, `keras-torch`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `KerasHubRetinaNetDetect` (09: PASS), `DFineDetect` (10: PASS) | `PASS` |
| `rfdetr` | `3.11` | `RF-DETR` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `RFDETRDetect` (11: PASS) | `PASS` |
| `detectron2` | `3.11` | `Detectron2` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `Detectron2FasterRCNNDetect` (12: PASS) | `PASS` |
| `mmdet` | `3.11` | `MMDetection` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `MMDetRTMDetDetect` (13: PASS) | `PASS` |
| `paddle` | `3.11` | `PaddleDetection` | Linux 6.6 / Colab (`paddlepaddle` CPU wheel) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PaddlePPYOLOEDetect` (14: PASS) | `PASS` |
| `super-gradients` | `3.10` | `SuperGradients` | Linux 6.6 / Tesla T4 (`cuda:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `SuperGradientsYOLONASDetect` (15: PASS) | `PASS` |
| `tensorflow` | `3.11` | `TensorFlow` | Linux 6.6 / Colab (`/CPU:0`) | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `PASS` | `TensorFlowSSDMobileNetV2Detect` (16: PASS) | `PASS` |
| `florence2` | `3.11` | `Hugging Face` | - | `SKIPPED` | `SKIPPED` | `SKIPPED` | `SKIPPED` | `SKIPPED` | `SKIPPED` | `Florence2Detect` (17: SKIPPED open-vocab) | `SKIPPED` |
| `locate-anything` | `3.11.8` | `Hugging Face` | - | `SKIPPED` | `SKIPPED` | `SKIPPED` | `SKIPPED` | `SKIPPED` | `SKIPPED` | `LocateAnythingDetect` (18: SKIPPED open-vocab) | `SKIPPED` |

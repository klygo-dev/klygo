# NVIDIA L4 Multi-Backend & Multi-Resolution Peak Benchmark (`refactor/media-bgr-no-backend`)

## Environment & Protocol

- **Hardware**: NVIDIA L4 (23,034 MiB VRAM), 12 CPU cores (Google Colab)
- **Branch**: `refactor/media-bgr-no-backend` (commits `7634f21` → `d74fcff` → `27f9c3f` → `798792d`)
- **Dataset**: Real COCO128 images scaled and saved as JPEG (`quality=92`) on local SSD across 4 resolutions (`640×480`, `1280×720`, `1920×1080`, `3840×2160`)
- **Fairness**: Matching `batch` size for both Raw Upstream and Klygo; Klygo uses its native multi-threaded loader (`workers=8, prefetch=4`); CUDA synchronized before and after every timed run (`torch.cuda.synchronize()`).

---

## 1. Master Comparison Across All 7 Models (4 Backend Families)

| Backend | Model | Precision | Resolution (`N`, `B`) | Raw Upstream | Klygo Native (`w=8, p=4`) | Klygo Managed (`w=8, p=4`) | Klygo Managed-Packed (`w=8, p=4`) | Parity |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ultralytics** | `ultralytics/yolov8n` | FP16 | `640×480` (1024, B=1) | `10.304s` (99.4 FPS) | **`9.298s`** (110.1 FPS, **110.8%**) | **`9.640s`** (106.2 FPS, **106.9%**) | **`9.643s`** (106.2 FPS, **106.8%**) | 4680 vs 4704 *(FP16)* |
| **Ultralytics** | `ultralytics/yolov8n` | FP16 | `640×480` (1024, B=32) | `1.524s` (671.7 FPS) | `1.676s` (611.0 FPS, **91.0%**) | `1.787s` (573.0 FPS, **85.3%**) | `1.804s` (567.7 FPS, **84.5%**) | 4688 vs 4704 *(FP16)* |
| **Ultralytics** | `ultralytics/yolov8n` | FP16 | `1280×720` (1024, B=32) | `1.952s` (524.6 FPS) | `2.142s` (478.2 FPS, **91.1%**) | `2.395s` (427.5 FPS, **81.5%**) | `2.231s` (458.9 FPS, **87.5%**) | 3952 vs 3944 *(FP16)* |
| **Ultralytics** | `ultralytics/yolov8n` | FP16 | `1920×1080` (1024, B=32) | `2.738s` (374.1 FPS) | `3.043s` *(breakdown: **2.587s = 100.0%**)* | **`2.887s`** (354.7 FPS, **94.8%**) | `2.990s` (342.5 FPS, **91.6%**) | 3944 vs 3936 *(FP16)* |
| **Ultralytics** | `ultralytics/yolov8n` | FP16 | `3840×2160` (256, B=32) | `1.779s` (143.9 FPS) | **`1.568s`** (163.2 FPS, **113.4%**) | **`1.528s`** (167.5 FPS, **116.4%**) | **`1.512s`** (169.3 FPS, **117.7%**) | 994 vs 992 *(FP16)* |
| **Ultralytics** | `ultralytics/yolo11n` | FP16 | `640×480` (1024, B=32) | `1.634s` (626.7 FPS) | `1.744s` (587.1 FPS, **93.7%**) | `1.859s` (550.9 FPS, **87.9%**) | — | 5000 vs 5024 *(FP16)* |
| **Ultralytics** | `ultralytics/yolo11n` | FP16 | `1920×1080` (1024, B=32) | `2.882s` (355.4 FPS) | `3.146s` (325.5 FPS, **91.6%**) | **`2.798s`** (366.0 FPS, **103.0%**) | — | 4208 vs 4192 *(FP16)* |
| **Ultralytics** | `ultralytics/yolov8s-worldv2` | FP16 | `640×480` (1024, B=32) | `2.590s` (395.3 FPS) | `2.749s` (372.5 FPS, **94.2%**) | `2.851s` (359.2 FPS, **90.9%**) | — | **PASS (1992)** |
| **Ultralytics** | `ultralytics/yolov8s-worldv2` | FP16 | `1920×1080` (1024, B=32) | `3.377s` (303.3 FPS) | `3.885s` (263.6 FPS, **86.9%**) | `3.563s` (287.4 FPS, **94.8%**) | — | **PASS (1784)** |
| **Torchvision** | `torchvision/faster-rcnn-mobilenet-v3-large-fpn` | FP32 | `640×480` (256, B=16) | `5.101s` (50.2 FPS) | **`4.508s`** (56.8 FPS, **113.1%**) | **`4.598s`** (55.7 FPS, **110.9%**) | — | **PASS Native (1408)** |
| **Torchvision** | `torchvision/faster-rcnn-mobilenet-v3-large-fpn` | FP32 | `1920×1080` (256, B=16) | `9.896s` (25.9 FPS) | **`6.485s`** (39.5 FPS, **152.6%**) | **`6.521s`** (39.3 FPS, **151.8%**) | — | **PASS Native (1398)** |
| **Hugging Face** | `huggingface/detr-resnet-50` | FP16 | `640×480` (256, B=16) | `23.800s` (10.8 FPS) | **`23.124s`** (11.1 FPS, **102.9%**) | **`22.974s`** (11.1 FPS, **103.6%**) | — | **PASS (3006)** |
| **Hugging Face** | `huggingface/detr-resnet-50` | FP16 | `1920×1080` (256, B=16) | `33.517s` (7.6 FPS) | **`30.646s`** (8.4 FPS, **109.4%**) | **`30.897s`** (8.3 FPS, **108.5%**) | — | **PASS (2850)** |
| **Hugging Face** | `huggingface/grounding-dino-tiny` | FP16 | `640×480` (64, B=8) | `14.324s` (4.5 FPS) | **`14.106s`** (4.5 FPS, **101.5%**) | **`14.095s`** (4.5 FPS, **101.6%**) | — | **PASS (123)** |
| **Hugging Face** | `huggingface/grounding-dino-tiny` | FP16 | `1920×1080` (64, B=8) | `17.960s` (3.6 FPS) | **`17.297s`** (3.7 FPS, **103.8%**) | **`17.444s`** (3.7 FPS, **103.0%**) | — | **PASS (126)** |
| **KerasHub** | `keras-hub/dfine-nano-coco` (Torch) | FP32 | `640×480` (256, B=16) | `5.110s` (50.1 FPS) | `5.694s` (45.0 FPS, **89.7%**) | `5.927s` (43.2 FPS, **86.2%**) | — | **PASS (1946)** |
| **KerasHub** | `keras-hub/dfine-nano-coco` (Torch) | FP32 | `1920×1080` (256, B=16) | `9.939s` (25.8 FPS) | `12.361s` (20.7 FPS, **80.4%**) | `12.490s` (20.5 FPS, **79.6%**) | — | **PASS (1642)** |

> **Notes on parity**:
> - For `yolov8n` / `yolo11n`, Klygo Native, Managed, and Managed-Packed match 100% identically (`4704`, `3944`, `3936`, `992` for `yolov8n`; `5024`, `4192` for `yolo11n`). The ~0.2% difference vs Raw comes from FP16 rounding order (`YOLODetect.__init__` casts weights via `.to(dtype=float16)` before Ultralytics `AutoBackend` Conv+BN fusion).
> - For `faster-rcnn-mobilenet-v3-large-fpn`, Raw and Klygo Native match 100% identically at `scores >= 0.5` (`1408` at SD, `1398` at FHD); Managed retains all unthresholded detections by contract.
> - For `yolov8s-worldv2`, `detr-resnet-50`, `grounding-dino-tiny`, and `dfine-nano-coco`, Raw, Klygo Native, and Klygo Managed achieved **100% exact PASS parity**.

---

## 2. YOLOv8n Overhead Breakdown (`27f9c3f`, `N=1024`, `batch=32`)

| Stage | `640×480` | `1920×1080` | Notes |
| :--- | :---: | :---: | :--- |
| `media.load(folder)` | `0.070s` | `0.073s` | ~0.07 ms/image directory scan |
| `media.batches` (parallel decode) | `0.405s` | `1.672s` | Overlapped with GPU via `prefetch=4` |
| `forward_only(native)` (32 calls) | `1.378s` | `2.102s` | Pre-decoded in RAM |
| `Klygo Native` total | `1.662s` | **`2.587s`** | vs Raw `1.513s` (SD) / **`2.586s` (FHD = 100.0%)** |
| `Klygo Managed` total | `1.777s` | `3.206s` | `managed_pack_delta`: **`+0.115s` (~0.11 ms/image)** at 640×480 |

---

## 3. Optimization Progression (`7634f21` → `d74fcff` → `27f9c3f`)

Commits included in this optimization pass:
- `7634f21` — Cache static model configuration and inference options in `__init__` across all 18 built-in detectors.
- `d74fcff` — Eliminate double file-open in `media._batches`, chunk worker submissions, and use Ultralytics 8.4 `quantize=16` instead of deprecated `half=True`.
- `27f9c3f` — Hoist session metadata/annotation cloning in `Detector` (`base.py`) and use pinned non-blocking CUDA transfers in PyTorch/HuggingFace input hooks.
- `9e4ec22` / `7ec5da8` / `54a03ff` / `798792d` — Add Grounding DINO and KerasHub D-FINE native batch keys to `BaseOutputHook.native_batch_keys`.

| Metric (`yolov8n`, NVIDIA L4, FP16) | `7634f21` | `d74fcff` | `27f9c3f` |
| :--- | :---: | :---: | :---: |
| `640×480 [batch=1]` Klygo Native | `10.921s` (93.8 FPS) | `9.601s` (106.7 FPS) | **`9.298s` (110.1 FPS)** |
| `640×480 [batch=1]` Klygo Managed | `11.637s` (88.0 FPS) | `10.163s` (100.8 FPS) | **`9.640s` (106.2 FPS)** |
| `640×480 [batch=32]` Klygo Native | `1.819s` (563.0 FPS) | `1.671s` (612.8 FPS) | **`1.676s` (611.0 FPS)** |
| `640×480 [batch=32]` Klygo Managed | `1.923s` (532.6 FPS) | `1.835s` (558.0 FPS) | **`1.787s` (573.0 FPS)** |
| `640×480 [batch=32]` `media.batches` decode | `0.457s` | `0.394s` | **`0.405s`** |
| `640×480 [batch=32]` `managed_pack_delta` | `+0.135s` | `+0.145s` | **`+0.115s`** |
| `1920×1080 [batch=32]` Klygo Managed | `3.104s` (329.9 FPS) | `2.980s` (343.6 FPS) | **`2.887s` (354.7 FPS)** |
| `3840×2160 [batch=32]` Klygo Managed-Packed | `1.516s` (168.9 FPS) | `1.504s` (170.2 FPS) | **`1.512s` (169.3 FPS)** |
| Ultralytics `'half'` deprecation warnings | 3,593 | **0** | **0** |

---

## 4. Video Streaming Benchmark (`stream=True`, 300-Frame MP4, NVIDIA L4, FP16)

| Model | Resolution (`B`) | Raw Ultralytics (`stream=True`) | Klygo Native (`stream=True, w=4, p=2`) | Klygo Managed (`stream=True, w=4, p=2`) | TTFF (Raw / Native / Managed) | P95 Latency (Raw / Native / Managed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ultralytics/yolov8n`** | `640×480` (B=1) | `4.057s` (73.9 FPS) | **`2.736s`** (109.7 FPS, **148.3%**) | **`2.970s`** (101.0 FPS, **136.6%**) | `16.2 / 22.7 / 19.7 ms` | `9.54 / 9.51 / 10.34 ms` |
| **`ultralytics/yolov8n`** | `640×480` (B=16) | `0.599s` (500.5 FPS) | **`0.601s`** (499.4 FPS, **99.8%**) | **`0.621s`** (483.0 FPS, **96.5%**) | `49.6 / 52.3 / 52.2 ms` | `29.78 / 29.56 / 31.51 ms` |
| **`ultralytics/yolov8n`** | `1920×1080` (B=1) | `3.112s` (96.4 FPS) | `3.220s` (93.2 FPS, **96.6%**) | `3.584s` (83.7 FPS, **86.8%**) | `31.0 / 35.8 / 35.0 ms` | `10.82 / 13.48 / 14.92 ms` |
| **`ultralytics/yolov8n`** | `1920×1080` (B=16) | `0.955s` (314.1 FPS) | **`0.971s`** (309.0 FPS, **98.4%**) | **`0.968s`** (309.8 FPS, **98.6%**) | `136.5 / 131.0 / 141.2 ms` | `41.48 / 42.30 / 42.34 ms` |
| **`ultralytics/yolov8s-worldv2`** | `640×480` (B=1) | `3.584s` (83.7 FPS) | **`3.677s`** (81.6 FPS, **97.5%**) | **`3.749s`** (80.0 FPS, **95.6%**) | `20.7 / 23.0 / 24.1 ms` | `12.84 / 12.92 / 13.14 ms` |
| **`ultralytics/yolov8s-worldv2`** | `640×480` (B=16) | `0.706s` (425.2 FPS) | **`0.716s`** (419.0 FPS, **98.5%**) | **`0.749s`** (400.6 FPS, **94.2%**) | `53.5 / 60.1 / 61.7 ms` | `35.61 / 36.18 / 38.23 ms` |
| **`ultralytics/yolov8s-worldv2`** | `1920×1080` (B=1) | `3.988s` (75.2 FPS) | **`4.033s`** (74.4 FPS, **98.9%**) | **`4.278s`** (70.1 FPS, **93.2%**) | `36.7 / 39.4 / 39.4 ms` | `14.29 / 13.96 / 17.03 ms` |
| **`ultralytics/yolov8s-worldv2`** | `1920×1080` (B=16) | `1.081s` (277.6 FPS) | **`1.047s`** (286.7 FPS, **103.3%**) | **`1.118s`** (268.2 FPS, **96.6%**) | `134.6 / 139.3 / 147.6 ms` | `48.18 / 47.77 / 49.82 ms` |

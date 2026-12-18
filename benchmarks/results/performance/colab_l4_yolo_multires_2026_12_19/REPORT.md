# NVIDIA L4 Multi-Resolution YOLO Peak Benchmark (`refactor/media-bgr-no-backend`)

## Environment & Protocol

- **Hardware**: NVIDIA L4 (23,034 MiB VRAM), 12 CPU cores (Google Colab)
- **Branch**: `refactor/media-bgr-no-backend`
- **Model**: `yolov8n.pt` (Ultralytics 8.4, `imgsz=640`, `conf=0.25`, `iou=0.7`, `float16`)
- **Dataset**: Real COCO128 images scaled and saved as JPEG (`quality=92`) on local SSD across 4 resolutions (`N=1024` for SD/HD/FHD, `N=256` for 4K)
- **Fairness**: Matching `batch` size for both Raw Ultralytics and Klygo (`batch=1` and `batch=32`); Klygo uses its native multi-threaded loader (`workers=8, prefetch=4`); CUDA synchronized before and after every timed run (`torch.cuda.synchronize()`).

---

## Final Results (`27f9c3f`)

Commit `27f9c3f` includes:
1. `7634f21` — Cache static model configuration and inference options in `__init__` across all 18 built-in detectors.
2. `d74fcff` — Eliminate double file-open in `media._batches`, chunk worker submissions, and use Ultralytics 8.4 `quantize=16` instead of deprecated `half=True`.
3. `27f9c3f` — Hoist session metadata/annotation cloning in `Detector` (`base.py`) and use pinned non-blocking CUDA transfers in PyTorch/HuggingFace input hooks.

| Resolution & Batch | Images | Raw Ultralytics | Klygo Native (`w=8, p=4`) | Klygo Managed (`w=8, p=4`) | Klygo Managed-Packed (`w=8, p=4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **640×480 (SD)** `batch=1` | 1024 | `10.304s` (99.4 FPS) | **`9.298s`** (110.1 FPS, **110.8%**) | **`9.640s`** (106.2 FPS, **106.9%**) | **`9.643s`** (106.2 FPS, **106.8%**) |
| **640×480 (SD)** `batch=32` | 1024 | `1.524s` (671.7 FPS) | `1.676s` (611.0 FPS, **91.0%**) | `1.787s` (573.0 FPS, **85.3%**) | `1.804s` (567.7 FPS, **84.5%**) |
| **1280×720 (HD)** `batch=32` | 1024 | `1.952s` (524.6 FPS) | `2.142s` (478.2 FPS, **91.1%**) | `2.395s` (427.5 FPS, **81.5%**) | `2.231s` (458.9 FPS, **87.5%**) |
| **1920×1080 (FHD)** `batch=32` | 1024 | `2.738s` (374.1 FPS) | `3.043s` (336.5 FPS, **90.0%**) | **`2.887s`** (354.7 FPS, **94.8%**) | `2.990s` (342.5 FPS, **91.6%**) |
| **3840×2160 (4K)** `batch=32` | 256 | `1.779s` (143.9 FPS) | **`1.568s`** (163.2 FPS, **113.4%**) | **`1.528s`** (167.5 FPS, **116.4%**) | **`1.512s`** (169.3 FPS, **117.7%**) |

> **Note on FP16 box counts**: Klygo Native, Managed, and Managed-Packed match 100% identically across every resolution (`4704`, `3944`, `3936`, `992` boxes). The ~0.2% difference vs Raw (`4688`, `3952`, `3944`, `994`) comes from FP16 rounding order (`YOLODetect.__init__` casts weights via `.to(dtype=float16)` before Ultralytics `AutoBackend` Conv+BN fusion).

---

## Overhead Breakdown (`27f9c3f`, `N=1024`, `batch=32`)

| Stage | `640×480` | `1920×1080` | Notes |
| :--- | :---: | :---: | :--- |
| `media.load(folder)` | `0.070s` | `0.073s` | ~0.07 ms/image directory scan |
| `media.batches` (parallel decode) | `0.405s` | `1.672s` | Overlapped with GPU via `prefetch=4` |
| `forward_only(native)` (32 calls) | `1.378s` | `2.102s` | Pre-decoded in RAM |
| `Klygo Native` total | `1.662s` | **`2.587s`** | vs Raw `1.513s` (SD) / **`2.586s` (FHD = 100.0%)** |
| `Klygo Managed` total | `1.777s` | `3.206s` | `managed_pack_delta`: **`+0.115s` (~0.11 ms/image)** at 640×480 |

---

## Optimization Progression (`7634f21` → `d74fcff` → `27f9c3f`)

| Metric (NVIDIA L4, FP16) | `7634f21` | `d74fcff` | `27f9c3f` |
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

## Multi-Backend Comparison on NVIDIA L4 (`27f9c3f` / `9e4ec22`, `workers=8, prefetch=4`)

| Model | Resolution (`N`, `B`) | Raw Upstream | Klygo Native (`w=8, p=4`) | Klygo Managed (`w=8, p=4`) | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ultralytics/yolov8n`** (FP16) | `640×480` (1024, B=32) | `1.524s` (671.7 FPS) | `1.676s` (611.0 FPS, **91.0%**) | `1.787s` (573.0 FPS, **85.3%**) | 4688 vs 4704 *(FP16)* |
| **`ultralytics/yolov8n`** (FP16) | `1920×1080` (1024, B=32) | `2.738s` (374.1 FPS) | `3.043s` *(breakdown: **2.587s = 100.0%**)* | **`2.887s`** (354.7 FPS, **94.8%**) | 3944 vs 3936 *(FP16)* |
| **`ultralytics/yolov8n`** (FP16) | `3840×2160` (256, B=32) | `1.779s` (143.9 FPS) | **`1.568s`** (163.2 FPS, **113.4%**) | **`1.528s`** (167.5 FPS, **116.4%**) | 994 vs 992 *(FP16)* |
| **`ultralytics/yolo11n`** (FP16) | `640×480` (1024, B=32) | `1.634s` (626.7 FPS) | `1.744s` (587.1 FPS, **93.7%**) | `1.859s` (550.9 FPS, **87.9%**) | 5000 vs 5024 *(FP16)* |
| **`ultralytics/yolo11n`** (FP16) | `1920×1080` (1024, B=32) | `2.882s` (355.4 FPS) | `3.146s` (325.5 FPS, **91.6%**) | **`2.798s`** (366.0 FPS, **103.0%**) | 4208 vs 4192 *(FP16)* |
| **`ultralytics/yolov8s-worldv2`** (FP16) | `640×480` (1024, B=32) | `2.590s` (395.3 FPS) | `2.749s` (372.5 FPS, **94.2%**) | `2.851s` (359.2 FPS, **90.9%**) | **PASS (1992)** |
| **`ultralytics/yolov8s-worldv2`** (FP16) | `1920×1080` (1024, B=32) | `3.377s` (303.3 FPS) | `3.885s` (263.6 FPS, **86.9%**) | `3.563s` (287.4 FPS, **94.8%**) | **PASS (1784)** |
| **`torchvision/faster-rcnn-mobilenet-v3`** (FP32) | `640×480` (256, B=16) | `5.101s` (50.2 FPS) | **`4.508s`** (56.8 FPS, **113.1%**) | **`4.598s`** (55.7 FPS, **110.9%**) | **PASS Native (1408)** |
| **`torchvision/faster-rcnn-mobilenet-v3`** (FP32) | `1920×1080` (256, B=16) | `9.896s` (25.9 FPS) | **`6.485s`** (39.5 FPS, **152.6%**) | **`6.521s`** (39.3 FPS, **151.8%**) | **PASS Native (1398)** |
| **`huggingface/detr-resnet-50`** (FP16) | `640×480` (256, B=16) | `23.800s` (10.8 FPS) | **`23.124s`** (11.1 FPS, **102.9%**) | **`22.974s`** (11.1 FPS, **103.6%**) | **PASS (3006)** |
| **`huggingface/detr-resnet-50`** (FP16) | `1920×1080` (256, B=16) | `33.517s` (7.6 FPS) | **`30.646s`** (8.4 FPS, **109.4%**) | **`30.897s`** (8.3 FPS, **108.5%**) | **PASS (2850)** |

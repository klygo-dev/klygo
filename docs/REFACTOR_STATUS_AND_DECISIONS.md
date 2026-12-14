# Klygo — Trạng thái Refactor, Quyết định Kiến trúc và Việc cần làm

Cập nhật: **14/12/2026** (nhánh `improvements_and_optimization`).

Tài liệu này hợp nhất đặc tả refactor (`Media`, `Preprocessing`, `Inference`, `Graphics`, `License`), trạng thái code local hiện tại, các quyết định kiến trúc đã chốt và danh sách các mục còn lại chưa triển khai.

---

## 1. Các mục đã triển khai trên code

1. **Media & Pixel (`klygo/media/`)**:
   - Chuẩn hóa `_PixelArray` và `_color_space` (`RGB`, `BGR`, `RGBA`, `BGRA`, `GRAY`, `HSV`, `LAB`, `HLS`) trong `klygo/media/_pixels.py`.
   - Hỗ trợ `to_pil(color=...)` và `to_array(color=...)`, giữ `uint8`/`float32` tường minh, giữ `LazyImage` / `MediaFrames` / `trace` / `source_path`.
2. **Preprocessing (`klygo/preprocessing/`)**:
   - Thay pixel executor sang NumPy/OpenCV/SciPy (`scipy>=1.10`), dùng RNG cục bộ `np.random.default_rng`.
   - Xóa toàn bộ **32 API cũ** khỏi `transforms.py` và `preprocessing.__all__` (hiện `preprocessing.__all__` giữ 102 public exports gồm 66 transforms + `Compose`, `trace`, `metrics`).
3. **Input Hooks & Keras (`klygo/models/detection/`)**:
   - Xóa `_hooks_transforms.py` và `_keras_detector.py`.
   - Còn **8 Input Hooks** (`TorchImageInput`, `TorchvisionInput`, `KerasImageInput`, `Detectron2Input`, `MMDetectionInput`, `TFDetectionInput`, `PaddleDetectionInput`, `HuggingFaceTensorInput`) và **0 Transform Hooks**.
   - Các detector Keras (`keras_hub_dfine`, `keras_hub_retinanet`, `keras_cv_yolov8`) kế thừa trực tiếp `Detector`.
4. **4 Mode Inference (`MN` / `HR`)**:
   - `managed` / `native` (`MN`) dùng Klygo `media.load`, `workers`, `batch`, `prefetch`.
   - `raw` / `hybrid` (`HR`) bỏ qua `media.load`, hỗ trợ đầu vào chia batch sẵn tối đa **`list[list]`** (`is_prebatched_source()` trong `_inference.py` và `_predict_backend()` trong `base.py`), và hỗ trợ capture/stream (`0`, `rtsp://`) cho cả `raw` lẫn `hybrid` trên `UltralyticsSource`.
5. **Graphics & Detection (`klygo/graphics/`, `klygo/models/detection/results.py`)**:
   - `graphics.draw()` độc lập hoàn toàn Ultralytics (OpenCV mặc định cho ASCII, Pillow cho Unicode/custom font, hỗ trợ `color` nguồn, bảng 20 màu `COLOR_PALETTE`, đặt badge ngoài khung nhỏ).
   - Đổi `Detection._render()` sang `Detection.plot(format=...)`, đồng bộ `show()` và `save()`.
6. **Origin-vs-Raw Optimization Benchmark (`benchmarks/compatibility/run_origin_vs_raw_benchmark.py`)**:
   - Benchmark tối ưu độc lập ngoài 3 level (`LV1/LV2/LV3`), đo công bằng **chỉ giữa `Original` và `Raw`** trên đủ **13 model đại diện của 13 backend** (4 ảnh COCO128, `warmup=10`, `repeats=30`, Colab Tesla T4, commits `80ac09c` + `1e9e8ab`).
   - **Tiêu chuẩn đánh giá**:
     - `PASS`: `parity_ok == True` và `raw_efficiency_pct >= 99.0%`
     - `WARN`: `parity_ok == True` và `95.0% <= raw_efficiency_pct < 99.0%`
     - `NEEDS_FIX`: `parity_ok == False` hoặc `raw_efficiency_pct < 95.0%`
   - **Kết quả đo đủ 13/13 backend (`parity_ok = true` cả 13/13, 0 lỗi)**:
     - **8 PASS (`>= 99%`)**: `keras/tiny-yolov2-voc` (`147.31%`), `mmdet/rtmdet-tiny` (`118.13%`), `keras-hub/dfine-nano-coco` (`117.13%`), `keras-cv/yolo-v8-m-pascalvoc` (`105.44%`), `paddledetection/ppyoloe-plus-s-coco` CPU (`103.16%`), `tensorflow/ssd-mobilenet-v2-320-coco` 1-img (`101.48%`), `detectron2/faster-rcnn-r50-fpn` (`100.65%`), `huggingface/detr-resnet-50` (`100.11%`).
     - **2 WARN (`95%..99%`)**: `rfdetr/nano` (`97.91%`, `+1.08 ms`), `ultralytics/yolov8n` (`96.41%`, `+0.89 ms`).
     - **3 NEEDS_FIX (`< 95%`)**:
       - `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn`: **`94.89%`** (`37.30 -> 39.31 ms`, `+2.01 ms`, `input_hook_ms: 12.452`).
       - `super-gradients/yolo-nas-s`: **`93.76%`** (`262.58 -> 280.06 ms`, `+17.47 ms`, `p95=441.37 ms`).
       - `torch/tiny-yolov2-voc`: đã tối ưu `TorchImageInput` (`aminmax`/`isfinite` chạy trên target device thay vì CPU) giúp tăng từ **`58.92%` (`36.25 ms`) lên `93.14%` (`24.50 ms`)**; phần chênh còn lại `+1.68 ms` là `predict()` wrapper dispatch + `torch.isfinite(batch).all()`.
   - `python -m unittest test.models.test_inference_modes test.test_public_api test.test_public_imports`: **23/23 tests PASS** trên cả local lẫn Colab T4; `test.models.test_detection_hooks`: **23/23 tests PASS**.
7. **License (`LICENSE`, `pyproject.toml`, `README.md`)**:
   - Chuyển khai báo giấy phép sang **`AGPL-3.0-only`** kèm văn bản chính thức GNU AGPL v3.0 trong `LICENSE`.
   - *Lưu ý*: Chưa hoàn tất legal audit về quyền tái cấp phép contributor hoặc nghĩa vụ giấy phép toàn bộ dependency graph/weights bên thứ ba.

---

## 2. Quyết định kiến trúc đã chốt

- **Tách ranh giới `MN` vs `HR`**: `HR` không tự động `workers`/`batch_size`/`prefetch`; chỉ nhận ảnh đơn, 1 batch phẳng, hoặc tối đa `list[list]` chia sẵn từ ngoài. `input_hook` giữ stateless per-batch (chỉ ép `device`/`dtype`/layout cho 1 batch).
- **Đánh giá chất lượng LV2**: Dùng `klygo.metrics` cho `Hybrid`/`Managed`, giữ nguyên payload native cho `Raw`/`Native`.
- **Env độc lập**: Không gộp tất cả backend vào một env; giữ Keras Torch và TensorFlow chạy tách process/kernel; không thêm TensorBoard/VisualDL làm dependency bắt buộc của `klygo` core.

---

## 3. Các mục CẦN làm tiếp (chưa triển khai trong đợt này)

### Nhóm 1 — Cần xử lý ngay sau đợt này (ổn định local & workflow cơ bản)
1. **Sửa `full suite` local (1,077 tests)**:
   - Sửa ranh giới fixture/mock cho unit test model giả không chạm kiểm tra env thật (`resolve_and_validate_environment`).
   - Điều tra 2 failure child-interpreter báo thiếu `torchvision`.
   - Sửa 2 failure Keras native training test (thiếu `tensorboard` và lỗi cleanup trên Windows che lỗi gốc).
2. **Env lifecycle & `profiles.toml`**:
   - Sửa `environments.install(policy="repair")` khi prefix đã tồn tại và kiểm chứng `create / reuse / repair / cleanup`.
   - Rà soát dependency train/report từng profile mà không pollute core.
3. **Chạy trọn Integration & Training smoke**:
   - Chuẩn bị `artifacts/integration/coco15` và chạy lại `examples/integration/multi_backend_workflow.py` (`load → predict → evaluate → export → reload`).
   - Kiểm tra ngắn `train → resume → reports.load()` cho các backend trong phạm vi.

### Nhóm 2 — LV2 & Nghiệm thu hiệu năng (để sang đợt riêng)
4. **Benchmark LV2 chính thức (`models.benchmark()`)**:
   - Xây dựng `Original` reference độc lập và chạy **Raw Performance Gate (≥ 99% throughput, CI 95%)** cho đủ **18 detector** trên T4.
   - Đo chi phí `H / N / M`, profiling breakdown, và tối ưu phần điều phối/chuyển đổi ngoài model cho các cấu hình chưa đạt 99%.
   - Chạy quality benchmark (`P/R/F1/mAP`) đầy đủ trên tập dữ liệu đánh giá chuẩn.
5. **Legal & Release Audit**:
   - Kiểm tra `THIRD_PARTY_LICENSES.md`, quyền contributor cho việc chuyển `MIT -> AGPL-3.0-only`, và điều khoản license của từng backend/weights.

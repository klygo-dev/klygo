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
6. **Pre-benchmark RHNM & Original-vs-Raw Test (`benchmarks/compatibility/run_rhnm_prebenchmark_test.py`)**:
   - Bổ sung script test thực tế (không mock) kiểm tra parity `Original` vs `R/H/N/M`, `list[list]`, và đo hiệu năng paired `Original` vs `Raw` (99% throughput gate, CI 95%) để kiểm chứng độ ổn định `rhnm` mà không chỉnh sửa `klygo/models/_benchmark.py` (LV2).
   - **Kết quả chạy thật trên Colab Tesla T4 (`1d2c067`, CUDA 13.0, Driver `580.82.07`, 4 ảnh COCO128, `warmup=10`, `repeats=30`)**:
     - `keras-cv/yolo-v8-m-pascalvoc`: **PASS** — `Original 22.14 FPS` vs `Raw 30.09 FPS` (**`135.87%`**, `CI95 [131.44%, 140.88%]`), `parity_ok=true` (`3/3/3/3`).
     - `ultralytics/yolov8n`: **INCONCLUSIVE** — `Original 186.34 FPS` vs `Raw 181.53 FPS` (**`97.42%`**, `CI95 [95.63%, 99.27%]`), `parity_ok=true` (`10/10/10/10`).
     - `huggingface/detr-resnet-50`: **INCONCLUSIVE** — `Original 9.32 FPS` vs `Raw 9.27 FPS` (**`99.43%`**, `CI95 [98.62%, 100.26%]`), `parity_ok=true` (`16/16/16/16`).
     - `detectron2/faster-rcnn-r50-fpn`: `Original 7.49 FPS` vs `Raw 7.60 FPS` (**`101.43%`**, `CI95 [100.19%, 102.77%]`); `hybrid=53, managed=53, prebatched=53` (lệch `orig=23` do ngưỡng mặc định ở baseline).
     - `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn`: `Original 97.71 FPS` vs `Raw 95.20 FPS` (**`97.44%`**, `CI95 [93.66%, 101.31%]`); `hybrid=21, managed=22, prebatched=22` (lệch 1 box sát ngưỡng giữa `PIL` và `media.load`, `orig=9` do ngưỡng).
     - `torch/tiny-yolov2-voc`: `Original 195.17 FPS` vs `Raw 114.47 FPS` (**`58.65%`**, `CI95 [57.05%, 60.06%]`); `orig=hybrid=managed=prebatched=67600` (lộ bottleneck thật ở `TorchImageInput`, cần tối ưu ở P2; và lỗi kiểm tra `len(native_out)` khi trả batch tensor đã được vá ở script sau).
     - 7 cấu hình còn lại (`keras`, `keras-hub`, `tensorflow`, `rfdetr`, `mmdet`, `paddle`, `super-gradients`): gặp lỗi harness/stdout ở vòng chạy đầu (`np.stack` khác kích thước ở Keras, `batch=1` SavedModel ở TF, `set_dataset_processing_params` ở SG random, và nhiễu stdout khi parse JSON ở 4 backend) — đã vá toàn bộ trong `run_rhnm_prebenchmark_test.py` để sẵn sàng chạy lại ở lượt sau.
     - `python -m unittest test.models.test_inference_modes test.test_public_api test.test_public_imports`: **23/23 tests PASS** cả trên local lẫn Colab T4.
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

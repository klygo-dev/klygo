# Klygo — Trạng thái Refactor, Quyết định Kiến trúc và Việc cần làm

Cập nhật: **16/12/2026** (nhánh `improvements_and_optimization`).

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
   - Hiện có **9 Input Hooks** (`ImageBatchInput`, `TorchImageInput`, `TorchvisionInput`, `KerasImageInput`, `Detectron2Input`, `MMDetectionInput`, `TFDetectionInput`, `PaddleDetectionInput`, `HuggingFaceTensorInput`) và **0 Transform Hooks**.
   - Các detector Keras (`keras_hub_dfine`, `keras_hub_retinanet`, `keras_cv_yolov8`) kế thừa trực tiếp `Detector`.
4. **Hai kiểu đầu ra khi dự đoán**
   - Managed mặc định trả kết quả chuẩn hóa. Native (`native=True`) trả một kết quả của SDK cho mỗi ảnh.
   - Dùng danh sách ảnh phẳng và tham số `batch`. Dùng `stream=True` để nhận lần lượt từng kết quả.
5. **Graphics & Detection (`klygo/graphics/`, `klygo/models/detection/results.py`)**:
   - `graphics.draw()` độc lập hoàn toàn Ultralytics (OpenCV mặc định cho ASCII, Pillow cho Unicode/custom font, hỗ trợ `color` nguồn, bảng 20 màu `COLOR_PALETTE`, đặt badge ngoài khung nhỏ).
   - Đổi `Detection._render()` sang `Detection.plot(format=...)`, đồng bộ `show()` và `save()`.
6. **Đo Origin và Native**
   - Chạy `python -m benchmarks.origin_raw.run` theo [hướng dẫn](../benchmarks/origin_raw/README.md). Kiểm tra đầu ra rồi báo thời gian, độ chênh và khoảng tin cậy.
   - Số liệu T4 dưới đây thuộc phiên bản Raw cũ. Không gộp các lượt này với Native hiện tại.
   - **Kết quả đo đủ 13/13 backend trên GPU thật (Tesla T4, `2936a06`, `parity_ok = true` cả 13/13, 0 lỗi, 0 `NEEDS_FIX`)**:
     - **11 backend đầu**
       - `detectron2/faster-rcnn-r50-fpn`: **`[100.04%, 100.61%]`** (`mean 100.33%`)
       - `huggingface/detr-resnet-50`: **`[99.22%, 99.48%]`** (`mean 99.35%`)
       - `keras-cv/yolo-v8-m-pascalvoc`: **`[97.83%, 100.41%]`** (`mean 99.26%`)
       - `paddledetection/ppyoloe-plus-s-coco` (GPU, 8 ảnh): **`[97.87%, 99.84%]`** (`mean 98.93%`, `+1.567 ms`)
       - `rfdetr/nano`: **`[97.54%, 99.70%]`** (`mean 98.69%`)
       - `mmdet/rtmdet-tiny`: **`[97.13%, 98.31%]`** (`mean 97.75%`)
       - `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn`: **`[95.65%, 97.43%]`** (`mean 96.72%`)
       - `keras-hub/dfine-nano-coco`: **`[95.36%, 95.87%]`** (`mean 95.68%`, `input_hook_ms = 18.20 ms`)
       - `ultralytics/yolov8n`: **`[94.48%, 96.06%]`** (`mean 95.45%`, **`mean_overhead = +1.192 ms`**)
       - `keras/tiny-yolov2-voc`: **`[91.81%, 93.29%]`** (`mean 92.32%`, **`mean_overhead = +1.727 ms`**)
       - `torch/tiny-yolov2-voc`: **`[91.39%, 92.91%]`** (`mean 92.12%`, **`mean_overhead = +1.880 ms`**; cải thiện mạnh từ `58.92%`)
     - **2 backend còn lại**
       - `super-gradients/yolo-nas-s` (GPU, 8 ảnh, `fp16=False` đồng bộ): **`[98.74%, 104.32%]`** (`mean 101.96%`, `mean_overhead = -7.301 ms`, đã hết lỗi `+35 ms` khi đồng bộ `fp16`).
       - `tensorflow/ssd-mobilenet-v2-320-coco` (GPU, 8 ảnh qua `list[list]`): **`[101.13%, 109.31%]`** (`mean 106.12%`, `mean_overhead = -26.930 ms`).
   - `python -m unittest test.models.test_inference_modes test.models.test_detection_hooks`: **39/39 tests PASS**; `test.test_public_api test.test_public_imports`: PASS trên local và Colab T4.
7. **License (`LICENSE`, `pyproject.toml`, `README.md`)**:
   - Chuyển khai báo giấy phép sang **`AGPL-3.0-only`** kèm văn bản chính thức GNU AGPL v3.0 trong `LICENSE`.
   - *Lưu ý*: Chưa hoàn tất legal audit về quyền tái cấp phép contributor hoặc nghĩa vụ giấy phép toàn bộ dependency graph/weights bên thứ ba.
8. **Runtime Compatibility Audit & Expansion (`benchmarks/runtime_audit/`, `benchmarks/results/runtime_audit/`)**:
   - Inventory động toàn bộ registry (`klygo/models/models.json`): **71 model cụ thể** thuộc **18 detector class** (`benchmarks/results/runtime_audit/inventory.md`).
   - Sửa các lỗi tương thích thực tế trước và trong quá trình kiểm toán:
     - Ultralytics (`YOLODetect`, `YOLOWorldDetect`): truyền tường minh `device` và `half` vào `model.predict(...)`.
     - Hugging Face (`HuggingFaceTensorInput`): không ép CPU input về `float32` khi model dùng `bfloat16`/`float64`, hỗ trợ CPU `bfloat16` autocast và `hf_device_map` sharded/offloaded; bổ sung `accelerate>=1.5.2` cho profile `florence2`.
     - Nhóm Keras (`keras_cv`, `keras_hub`, `keras_tiny_yolov2`): áp `_keras_dtype_policy`, mở hỗ trợ engine `jax`, tách xử lý pure dtype và `mixed_float16`.
     - `SuperGradients` (`fp16=True` khi `dtype="float16"`), `PaddleDetection` (`paddle.amp.auto_cast(..., level="O1")`), `MMDetection` (`torch.amp.autocast`).
   - **Kết quả kiểm toán trên Colab Tesla T4 (18/18 detector class, 318 cases, commit `6d68927`)**:
     - **Verified Native-Supported Coverage:** **`219 / 219` (100.0%)** — `PASS=219`, `FAIL=0`, `MISSING=0`, `MISMATCH=0`, `UNSUPPORTED=24`, `REVIEW=0`, `SKIP=72`, `ENV_ERROR=0`, `OOM=2`, `TIMEOUT=1`, `UNKNOWN=0`.
     - Kết quả lịch sử của 18 detector dùng API bốn chế độ trước refactor.
     - **16/18 detector PASS `CUDA FP16`** (bao gồm cả `huggingface/locate-anything-3b` sau khi đổi `decord` → `eva-decord>=0.6.1` và chuyển `_PixelArray` → `PIL.Image` cho `process_vision_info`; 2 trường hợp không hỗ trợ FP16 là `tensorflow/ssd-mobilenet-v2-320-coco` và `mmdet/rtmdet-tiny` đều guard rõ `TypeError` → `UNSUPPORTED`).
     - 3 ghi nhận tài nguyên phần cứng/biên dịch (không phải lỗi Klygo): `huggingface/locate-anything-3b` `OOM` khi load FP32 trên máy Colab 12.7 GB RAM (2 case: `default`, `cuda+float32`); `keras-hub/retinanet-resnet50-fpn-coco` `TIMEOUT` (1 case: `engine:tensorflow+default`, còn engine `torch` `PASS` 100%).
     - Bảng tra cứu chính thức lưu tại `benchmarks/results/runtime_audit/compatibility_matrix.md`, `audit_results.json`, `audit_results.csv`, và `inventory.md`.
9. **Input Hooks (`ImageBatchInput`), Public `klygo.datasets.labels` & TensorFlow Dynamic Batch (commit `d1720f3`)**:
   - **Shared `ImageBatchInput`**: Thêm `ImageBatchInput` vào `klygo/models/detection/_hooks_inputs.py` (export tại `klygo/models/detection/hooks.py`) cho `SuperGradientsYOLONASDetect` và `RFDETRDetect`; xóa toàn bộ import `_images` trực tiếp khỏi `detectors/`.
   - **Public `klygo.datasets.labels`**: Di chuyển `klygo/models/detection/_labels.py` → `klygo/datasets/labels.py` (export qua `klygo/datasets/__init__.py`) gồm đầy đủ `COCO`, `COCO_CATEGORY_IDS`, `COCO_CATEGORY_NAMES`, `PASCAL_VOC`; cập nhật toàn bộ caller/test/docs và xóa `_labels.py`.
   - **TensorFlow Dynamic-Batch Signature (`tensorflow_ssd_mobilenet_v2.py`)**: Chấp nhận cả `tf.uint8` và `tf.float32` (NHWC 3 kênh), chỉ áp `tf.keras.ops.round` khi `spec.dtype == tf.uint8` (giữ nguyên pixel `float32` khi `spec.dtype == tf.float32`).
   - **Nghiệm thu tập trung trên Colab Tesla T4 (commit `d1720f3`, không chạy lại toàn bộ 318 case)**:
     - **Unit tests**: **24 / 24 PASS** (`test_input_hooks_labels_tf_batch`, `test_hooks_helpers_refactor`, `test_checkpoint_and_locking`, `test_public_api`, `test_public_imports`).
     - **1-shot smoke tests (`cuda`)**: `super-gradients/yolo-nas-s` và `rfdetr/nano` đều **PASS**, xác nhận `isinstance(det.input_hook, ImageBatchInput)` và trả `Detections(len=1)`.
     - **TensorFlow SSD runtime audit & dynamic-batch verification (`TF 2.22.0`, Tesla T4)**:
       - Artifact mặc định `tensorflow/ssd-mobilenet-v2-320-coco` (`shape=(1, None, None, 3), dtype=uint8`) hoạt động đúng trên `Managed / Native / Hybrid / Raw / Batch=1` và hardcode `batch=1` ngay trong graph TF OD (`Preprocessor/unstack` và `Postprocessor/BatchMultiClassNonMaxSuppression/Reshape_*`), kể cả khi re-wrap bằng `@tf.function` với `shape=(None, None, None, 3)` → giữ nguyên trạng thái `UNSUPPORTED` cho native `batch > 1` ở artifact mặc định theo đúng hợp đồng.
       - Khi nạp một dynamic-batch `tf.float32` SavedModel thực sự (`shape=(None, None, None, 3)`), `TensorFlowSSDMobileNetV2Detect` chạy native batch thực cho **`Batch=1`, `Batch=2`, `Batch=4`** trên đủ `managed / native / hybrid / raw` với `TFDetectionInput(processor=None)` và bảo toàn chính xác giá trị `float32` không bị `round`.
10. **So sánh nhiều model, seed và metric (`reports.aggregate_runs`, `graphics.curves`, `graphics.bars`)**:
   - `reports.aggregate_runs()` (`klygo/reports/analysis.py`) chấp nhận thêm report đơn hoặc đường dẫn đơn cho mỗi nhóm (hỗ trợ nhóm đơn, nhiều seed hoặc trộn lẫn), từ chối danh sách lồng, `bytes` và mapping sai cấu trúc với thông báo rõ tên nhóm/chỉ số.
   - `graphics.curves()` (`klygo/graphics/charts.py`) nhận trực tiếp report đơn (không tạo vùng sai số giả), nhận `metric: str | Sequence[str]` (tách 1 metric/Axes, cố định màu theo nhóm trên toàn Figure), bổ sung tham số keyword-only `rows`, `cols`, `best_marker` (chỉ đặt dấu cho run đơn / nhóm 1 run / `per_seed=True`, cảnh báo khi bật cho đường trung bình nhiều seed).
   - `graphics.bars()` (`klygo/graphics/charts.py`) nhận trực tiếp report đơn và kết quả `aggregate_runs()` bên cạnh danh sách dòng cũ; báo rõ metric khả dụng và gợi ý `metric_names` nếu toàn bộ cột yêu cầu bị thiếu.
   - Hoàn thiện ma trận kiểm thử `A01–A16` tại `test/reports/test_multi_model_comparison.py`, đồng bộ docs và ví dụ chạy được trên CPU (`MPLBACKEND=Agg`).

---

## 2. Quyết định kiến trúc đã chốt

- **Đầu vào** dùng chung đường đọc ảnh cho Managed và Native. Không truyền `mode` vào `predict`.
- **Đánh giá LV2** dùng `klygo.metrics` cho Managed. So sánh Native với đầu ra SDK tương ứng.
- **Env độc lập**: Không gộp tất cả backend vào một env; giữ Keras Torch và TensorFlow chạy tách process/kernel; không thêm TensorBoard/VisualDL làm dependency bắt buộc của `klygo` core.
- **Lộ trình backend sau khi hoàn tất đủ 3 level benchmark**:
  - **Trong giai đoạn hiện tại (hoàn tất đủ 3 level benchmark)**: Giữ nguyên toàn bộ 18 detector trong `klygo.models` để nghiệm thu và đo đầy đủ 3 level.
  - **Nhóm chuyển sang dạng tài liệu tích hợp (docs / custom detector recipe) + giữ lại các hook tương thích** *(5 backend)*: `tensorflow`, `super-gradients`, `keras-cv`, `mmdet`, `detectron2` — gỡ khỏi bộ model built-in mặc định sau khi xong 3 level vì ngừng phát triển / khóa version cũ / phải build native phức tạp (`TFDetectionInput/Output`, `ImageBatchInput`, `KerasImageInput`, `MMDetectionInput/Output`, `Detectron2Input/Output` vẫn được giữ lại).
  - **Nhóm giữ lại làm Core Built-in lâu dài**: `torch`, `torchvision`, `ultralytics`, `huggingface` (bao gồm cả `locate-anything-3b`), `rfdetr`, `keras` (engine `torch`), `keras-hub` (engine `torch`), và `paddledetection`.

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

### Nhóm 2 — LV2 và đo hiệu năng
4. **Benchmark LV2 chính thức (`models.benchmark()`)**:
   - Đo Original, Native và Managed trên cùng dữ liệu, ghi FPS và khoảng tin cậy 95% theo từng detector.
   - Tách chi phí điều phối và chuyển đổi ngoài model bằng profiling.
   - Chạy quality benchmark (`P/R/F1/mAP`) đầy đủ trên tập dữ liệu đánh giá chuẩn.
5. **Legal & Release Audit**:
   - Kiểm tra `THIRD_PARTY_LICENSES.md`, quyền contributor cho việc chuyển `MIT -> AGPL-3.0-only`, và điều khoản license của từng backend/weights.

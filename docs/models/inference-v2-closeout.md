# Inference V2 release checks

The current branch includes the RAM path, direct YOLO binding, video identity
reuse, stream lifetime probes and TensorFlow graph decoding for RetinaNet.
The earlier [L4 report](../../benchmarks/performance/L4_V2_FOLLOWUP.md)
describes the baseline. The release checks below remain per backend.

## Using the prediction API

```python
from klygo import models

model = models.load("ultralytics/yolov8n", device="cuda:0", dtype="float16")
stream = model.predict("bus.mp4", stream=True, batch=16, workers=4, prefetch=2)
try:
    for frame in stream:
        print(frame.frame_index, frame.xyxy.shape, frame.scores.shape)
finally:
    stream.close()
```

Use native=True for one backend item per input. Packed output requires
materialized Managed predictions. Copy frame.image before in-place drawing.
Keep the original input alive and unchanged while consuming shared pixels.

Plain contiguous uint8 HWC three-channel BGR arrays in a list or tuple with
default source controls run synchronously. Native snapshots the sequence and
shares pixel buffers. Managed retains source identity and metadata. Explicit
sampling, non-contiguous views, other colors, PIL and transforms use the
general path. Each prediction caches only the last video path and ID.
Bounding boxes are Nx6. Use xyxy for geometry and restore() explicitly to
return to original coordinates after a transform.

## Reproduce on an L4

Use the [pilot fixture](../../benchmarks/performance/L4_V2.md) and start in
the repository root. Use a fresh output directory for each matrix run.

```bash
export PYTHONPATH=.
for b in 1 4 8 16; do
  python benchmarks/performance/l4_probe.py bus.mp4 --batch "$b" --repeat 4 > "close$b.jsonl"
done
python benchmarks/performance/v2_summary.py close*.jsonl
python benchmarks/performance/v2_lifetime.py bus.mp4 --model ultralytics/yolov8n --frames 10000
KERAS_BACKEND=tensorflow python benchmarks/performance/v2_matrix.py bus.jpg retina-run --case 8 --frames 2 --batches 1 2 --repeats 1
python -m unittest test.models.test_inference_closeout test.models.test_bgr_tracking test.models.test_prediction_session
```

The RetinaNet TensorFlow path traces KerasHub's own decoder and invalidates
the cached graph on threshold or decoder changes. Native skips decoding.
Keep Torch and TensorFlow runs separate. A timeout before a timed sample
is incomplete. Inspect stage and packed_parity in the JSON result.

Use the [environment profiles](../../klygo/environments/profiles.toml) for
Detectron2, MMDetection, PaddleDetection, SuperGradients and LocateAnything.
Set MPLBACKEND=Agg in isolated Colab interpreters. Case 5 needs Python
3.11.8 and explicit consent to execute the pinned NVIDIA code. Only that
case accepts --allow-nvidia-code. Keep it off for other runs.

## L4 evidence at 6be4386

YOLOv8n FP16, 300 synthetic 1080p frames, four repetitions. Each batch
matched 1,405 upstream boxes for MP4 and RAM. Medians in frames per second.

|Batch|MP4 Origin|MP4 Native|MP4 Managed|RAM Origin|RAM Native|RAM Managed|
|---:|---:|---:|---:|---:|---:|---:|
|1|85.808|93.922|91.523|101.115|99.509|97.651|
|4|175.049|223.871|223.419|273.529|274.526|266.669|
|8|220.690|309.959|296.599|385.658|383.825|366.176|
|16|255.520|365.526|364.274|476.474|474.968|445.118|

The 10,000-frame L4 check repeatedly opened the same video, including
early exits, and retained the first frame for pixel verification. At close
42 there were zero batch threads, 2,239,561,728 bytes RSS, 12,851,712 bytes
of allocated torch CUDA memory and 274,726,912 reserved bytes. This is a
bounded repeated-stream check. Long continuous files need separate testing.

Use the paired intervals from v2_summary.py to evaluate Native/Origin at .98,
Managed/Origin at .97 and Managed/Native at .98. RAM B16 still has a
Managed throughput gap. Do not declare all backends validated from YOLO
numbers or unit tests using recording detectors. The 49 focused Colab tests
passed. Full Windows discovery and isolated backend checks are pending.

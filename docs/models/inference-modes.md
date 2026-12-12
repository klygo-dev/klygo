# Inference modes

All four modes use the same detector, weights and load configuration.

| Mode | Source reader | Result ownership | Streaming unit | Packed |
|---|---|---|---|---|
| `managed` (default) | Klygo | Klygo `Detections` | One detection frame | Materialized only |
| `native` | Klygo | Backend | Original payload per prepared batch | Unavailable |
| `hybrid` | Backend | Klygo `Detections` | One detection frame | Materialized only |
| `raw` | Backend | Backend | Native iterator items | Unavailable |

```python
from klygo import models

model = models.load("ultralytics/yolov8n")
managed = model.predict("street.jpg")
native = model.predict("street.jpg", mode="native")
hybrid = model.predict("street.jpg", mode="hybrid")
raw = model.predict("street.jpg", mode="raw")

stream = model.predict("video.mp4", mode="native", stream=True, batch=4)
try:
    for payload in stream:
        print(type(payload))
finally:
    stream.close()
```

Managed and native use the same input pipeline. They accept `batch`, `workers`,
`prefetch`, `sample_rate`, and `max_frames`. `vid_stride` is an alias for
`sample_rate`. Select `indexed` for eligible finite sources. Explicit
`stream=False` conflicts with an existing streaming source and `indexed=True`
conflicts with streaming. A live camera, URL or GStreamer capture needs
`stream=True` unless the caller already provides streaming MediaFrames.

In native mode, one prepared batch returns its original payload. Multiple
batches return a list of payloads, and an empty source returns an empty list.
Each payload may itself be a tensor, mapping, list or backend iterator.

Hybrid and raw pass the supplied source directly to the wrapper. Available
source types, backend streaming and the backend batch option depend on the
adapter. A list of decoded RGB PIL images is the common portable raw input.
Ultralytics additionally accepts upstream sources and supports backend streaming.
Its hybrid adapter supports local images, directories, videos and in-memory
images. It uses original pixels, pixel-space boxes, source paths for file inputs,
backend result order and class metadata from Ultralytics Results.
Missing metadata fails the prediction. Hybrid never opens a second media reader.

Raw returns the unchanged backend payload for non-streaming inference. For
`stream=True`, its closeable iterator yields original backend items and closes
the backend iterator when the session ends. Finish or close any streaming result
before using the same model again. Adapter input and prompt hooks remain active
at the native forward boundary.

An invalid configuration raises `ValueError` or `TypeError`. A declared
capability gap raises `NotImplementedError`. Backend execution errors propagate
with their original type. Keep loading and backend options in their registered
metadata groups. Execution controls are never remembered. The compatibility
method `predict_native()` delegates to `mode="raw"`.

## Native payload boundaries

Raw and Native both request the existing forward native branch. That branch is
backend-specific and is unchanged by this refactor:

| Family | Forward native payload |
|---|---|
| Torch/Keras Tiny YOLOv2 | Dense decoded box/class-score tensor |
| Torchvision | Original list of prediction dictionaries |
| Ultralytics YOLO/World | Original Results list or upstream generator |
| HF DETR | Original processor.post_process_object_detection result |
| HF Grounding DINO | Original model output before grounded postprocessing |
| HF Florence-2 | Original generation tensor/GenerateOutput |
| HF Locate Anything | Original nested per-image/per-query generation responses |
| KerasHub/KerasCV | Original Keras forward payload, with existing geometry grouping |
| TensorFlow SavedModel | Original signature output mapping |
| Detectron2 | Original prediction dictionaries containing Instances |
| MMDetection | Original DetDataSample list |
| PaddleDetection | Original model output mapping |
| SuperGradients | Original images prediction container |
| RF-DETR | Original supervision predictions; upstream controls scalar/list shape |

Some native branches return before decoding/postprocessing that Managed performs.
Native-to-Managed timing differences can include those backend operations as well
as Klygo normalization/packing. They are not an exact packing-overhead estimate.
Stage profiling covers actual forward calls; evaluation-only conversion is
excluded from stage samples and reported separately in ready timing. Load device,
dtype and device_map remain recorded as requests; None means an upstream default,
not an inferred CPU/float32 setting. Native runtime detection and memory samples
are separate from those requested settings.

## Indexed measurement and selected default

The existing path resolver keeps indexed=True; media.load still defaults to
indexed=False and caller-owned MediaFrames retain their choice. A local CPU
probe used the existing 16 real images and 32-frame real video, both modes,
batch 1/4, workers 0/2 and prefetch 0/2. Each of 64 cells had one warmup and three
measured repeats, with randomized cell order (seed 42). The model returned empty
outputs to isolate the base pipeline; these are not detector throughput results.

| Source / indexed | Init ms | First result / total ms | FPS | Peak RSS MiB | Three repeated accesses ms |
|---|---:|---:|---:|---:|---:|
| 16 images / False | 10.30 | 85.29 | 187.65 | 95.50 | 13.20 |
| 16 images / True | 5.08 | 92.59 | 172.81 | 92.96 | 14.04 |
| 32 video frames / False | 15.60 | 41.44 | 785.44 | 90.74 | 1.93 |
| 32 video frames / True | 4.61 | 42.17 | 759.56 | 91.65 | 2.26 |

Values are medians of cell medians. Initialization is included in total/FPS;
non-stream first delivery occurs when predict returns. RSS is a sampled absolute
process value, not zero-allocation or asymptotic-memory evidence. Indexed improved
initialization here, while total time and repeat access did not show a universal
win. This small workload does not justify changing the existing resolver default.
Index metadata still grows with item count. Raw does not use it; stream paths
consume their source iterators rather than selecting an indexed loader.

See the [validation report](inference-validation.md) for tested configurations and limits.

## Instance ownership

One active inference session per detector instance. Each inference thread owns
its instances; finish or close streams before reusing an instance. See the
[concurrency contract](thread-safety.md) for native limitations, shared resources,
benchmark seed behavior and validation status.

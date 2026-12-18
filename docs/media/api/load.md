# Load media

```python
media.load(source, stream=False, indexed=False, recursive=False, start=0, stop=None, sample_rate=1, max_frames=None, buffer_size=0, overflow="block", timeout=None, verbose=False)
```

Use a path to an image, folder, ZIP or video, a live source, or in-memory NumPy arrays, Pillow images and LazyImage objects. A sequence of in-memory images also works. OpenCV decodes ordinary color images into BGR NumPy arrays. Use [batches](batches.md) for output conversion.

## Select frames

The default collection stores lazy proxies. For large local collections, indexed=True creates proxies on access. For sequential iteration, stream=True yields frames once. Choose one of these two options.

```python
from klygo import media

with media.load("video.mp4", start=3, stop=14, sample_rate=4, max_frames=2) as frames:
    for frame in frames:
        print(frame.frame_index, frame.to_array().shape)
```

A video with at least 14 frames yields indices 3 and 7. The upper bound is exclusive and max_frames caps the sampled items. Directory indices refer to the sorted image paths. Set recursive=True to include subdirectories.

## Live capture

```python
with media.load(0, stream=True, buffer_size=2, overflow="drop_oldest", timeout=5) as camera:
    for frame in camera:
        print(frame.frame_index)
        break
```

Camera indices, network video URLs and GStreamer pipelines require streaming. A zero buffer reads on demand. A positive buffer can block the producer, discard the oldest queued frame (drop_oldest), or discard the incoming frame (drop_newest). Choose block to preserve order without dropping frames in Klygo.

The timeout bounds the wait for opening and each frame in seconds. Network URLs also pass supported timeout options to OpenCV. A driver that blocks indefinitely can keep the capture worker alive until the call returns. The worker releases the handle on its own thread.

The context manager closes resources on early exit. With manual iteration call frames.close() in a finally block. Pass the collection directly to [predict](../../models/inference-modes.md) to reuse these settings.

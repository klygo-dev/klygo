# Detection inference

Call predict with a path, in-memory images, or a prepared MediaFrames collection. Both output choices share the same source reader and batching. A batch controls the number of images per forward call. Results follow input order, including a short final batch.

| Options | Finite collection | Stream |
|---|---|---|
| native=False (default) | Detections | One-pass Detections |
| native=True | List of per-image backend outputs | Iterator of per-image backend outputs |

```python
from klygo import media, models

detector = models.load("ultralytics/yolov8n")
with media.load("clip.mp4", stream=True, sample_rate=3, max_frames=10) as frames:
    results = detector.predict(frames, batch=4, workers=2, prefetch=1)
    try:
        for result in results:
            print(result.frame_index, result.labels)
    finally:
        results.close()

native = detector.predict("clip.mp4", native=True, batch=4, max_frames=10)
print(len(native))
```

For at least ten selected images, Klygo prepares batches of 4, 4 and 2 and returns ten results. A single native image also returns a list. A backend adapter must define how structured batch outputs split. Ambiguous structures can raise UnsupportedInference.

## Source ownership

Pass stream, indexed, recursive, start, stop, sample_rate, max_frames, buffer_size, overflow and timeout directly to predict when supplying a raw source. See [media.load](../media/api/load.md). For an existing MediaFrames omit all those arguments, even explicit defaults. The caller owns that collection. Finish or close the prediction stream before starting another on the same detector.

## Input and restoration

The detector uses load-time input metadata. An input hook receives BGR NumPy arrays and prepares the backend representation. Without a hook, the batch preparation step applies the configured conversion. Pass prompt to predict for detectors that support it.

For finite managed output, packed=True stores annotations compactly. Geometric preprocessing leaves coordinates in processed space. Call results.restore(index=0) for one frame or results.restore() for the collection. Restore streamed detections individually while iterating. Backend outputs have their own API.

## Migration

Replace mode="native" with native=True and omit mode="managed". Use sample_rate for sampling. The former raw and hybrid routes have been removed. Call the backend SDK directly if it must own source reading. The predict_native convenience method uses the same flat native contract and rejects metadata overrides.

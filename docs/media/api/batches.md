# Prepare batches

```python
from klygo import media

with media.load("images", indexed=True) as frames:
    with media.batches(frames, batch=4, workers=2, prefetch=1) as batches:
        for group in batches:
            for source, pixels in zip(group.sources, group.data):
                print(source.frame_index, pixels.shape)
```

The defaults are batch=1, workers=0, prefetch=0, format="numpy", color=None, contiguous=False, stack=False and drop_last=False. Workers prepare items in order. Prefetch schedules batches ahead. Start with both at zero and measure on your source.

Each MediaBatch pairs its sources with data and per-item records. The data tuple keeps differently sized images separate. Color defaults to the result of preprocessing, ordinarily BGR for OpenCV images. NumPy accepts bgr, rgb, bgra, rgba, gray, hsv, lab and hls. Use format="pil" for Pillow with rgb, rgba or gray. Use contiguous=True for NumPy consumers that need C layout. Use stack=True for compatible NumPy shapes and dtypes. Set drop_last=True to discard a short final batch.

For inference, pass the original MediaFrames to predict. The detector calls batches internally and applies its input contract.

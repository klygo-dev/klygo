# `media.to_array`

```python
media.to_array(image, *, color="rgb")
```

Convert materialized or lazy images to numpy.ndarray in a declared channel order.

## Parameters

- `image`: PIL.Image.Image, NumPy HW/HWC uint8/float32 array or LazyImage.
  External arrays default to RGB/RGBA. Internal OpenCV pixels carry explicit
  BGR/BGRA metadata. Tensor inputs are rejected.
- `color`: rgb, bgr, rgba or bgra; defaults to rgb. This selects output color.

## Returns and effects

RGB/BGR outputs have three channels; RGBA/BGRA outputs have four. Float32 values remain float32 without range guessing. A same-order array may share source storage; conversion itself never changes source pixels.
Lazy images execute queued operations when materialized, retaining their trace.
No-operation array materialization skips the preprocessing executor and PIL.

## Errors

TypeError rejects unsupported representations/dtypes. ValueError rejects invalid
image shapes or unsupported color requests. Lazy file/video decoding can raise
FileNotFoundError or IndexError.

## Complete executable example

```python
from PIL import Image
from klygo import media

image = Image.new("RGB", (32, 24), (240, 20, 5))
array = media.to_array(image, color="bgr")
print(array.shape, array.dtype)
```

See [the standalone example](../../../examples/media/to_array.py),
[LazyImage](LazyImage.md) and [the module index](../README.md).

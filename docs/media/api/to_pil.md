# `media.to_pil`

```python
media.to_pil(image, *, color="rgb")
```

Convert materialized or lazy images to PIL.Image.Image in a declared channel order.

## Parameters

- `image`: PIL.Image.Image, NumPy HW/HWC uint8/float32 array or LazyImage.
  External arrays default to RGB/RGBA. Internal OpenCV pixels carry explicit
  BGR/BGRA metadata. Tensor inputs are rejected.
- `color`: rgb or rgba; defaults to rgb. This selects output color.

## Returns and effects

Returns RGB or RGBA PIL pixels. Multichannel NumPy float32 is rejected instead of silently quantized; explicitly rescale/cast first. PIL conversion uses a separate image when cache is disabled.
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
output = media.to_pil(image, color="rgba")
print(output.size, output.mode)
```

See [the standalone example](../../../examples/media/to_pil.py),
[LazyImage](LazyImage.md) and [the module index](../README.md).

# `preprocessing.resize`

Defined in `transforms.py`.

```python
preprocessing.resize(size: 'Size', keep_ratio: 'bool' = False, interpolation: 'str' = 'bilinear') -> 'Operation'
```

Build a resize image preprocessing operation.

**Parameters**

- `size` (Size): Target width and height.
- `keep_ratio` (bool; default `False`): Preserve input aspect ratio when true.
- `interpolation` (str; default `'bilinear'`): Resampling algorithm.

**Returns and effects:** Operation. Image operations remain deferred when applied to a `media.LazyImage`; calling `materialize` decodes pixels.

**Errors:** Invalid options or shapes can raise `TypeError` or `ValueError` while building or executing the operation. OpenCV or SciPy may report unsupported pixel data.

```python
from PIL import Image
from klygo import preprocessing as p, media
image = Image.new('RGB', (64, 48), (120, 80, 40))
operation = p.resize((32, 24))
result = operation(image)
print(operation.name, type(result).__name__)
```

Run [the standalone example](../../../examples/preprocessing/resize.py) and see the [module index](../README.md).


## Execution contract

Pixel operations use NumPy/OpenCV/SciPy and return NumPy pixels when evaluated eagerly. LazyImage inputs retain deferred execution. uint8-only operations reject float arrays; numeric operations preserve explicit float ranges. Geometry traces use actual rounded dimensions.

# `preprocessing.fit`

Defined in `transforms.py`.

```python
preprocessing.fit(size: 'Size', interpolation: 'str' = 'bilinear', centering: 'Tuple[float, float]' = (0.5, 0.5)) -> 'Operation'
```

Build a fit image preprocessing operation.

**Parameters**

- `size` (Size): Target width and height.
- `interpolation` (str; default `'bilinear'`): Resampling algorithm.
- `centering` (Tuple[float, float]; default `(0.5, 0.5)`): Value passed to the operation or evaluator.

**Returns and effects:** Operation. Image operations remain deferred when applied to a `media.LazyImage`; calling `materialize` decodes pixels.

**Errors:** Invalid options or shapes can raise `TypeError` or `ValueError` while building or executing the operation. OpenCV or SciPy may report unsupported pixel data.

```python
from PIL import Image
from klygo import preprocessing as p, media
image = Image.new('RGB', (64, 48), (120, 80, 40))
operation = p.fit((32, 24))
result = operation(image)
print(operation.name, type(result).__name__)
```

Run [the standalone example](../../../examples/preprocessing/fit.py) and see the [module index](../README.md).


## Execution contract

Pixel operations use NumPy/OpenCV/SciPy and return NumPy pixels when evaluated eagerly. LazyImage inputs retain deferred execution. uint8-only operations reject float arrays; numeric operations preserve explicit float ranges. Geometry traces use actual rounded dimensions.

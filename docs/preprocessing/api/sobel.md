# `preprocessing.sobel`

Defined in `transforms.py`.

```python
preprocessing.sobel(dx: 'int' = 1, dy: 'int' = 0, kernel: 'int' = 3) -> 'Operation'
```

Build a sobel image preprocessing operation.

**Parameters**

- `dx` (int; default `1`): Value passed to the operation or evaluator.
- `dy` (int; default `0`): Value passed to the operation or evaluator.
- `kernel` (int; default `3`): Filter or morphology kernel.

**Returns and effects:** Operation. Image operations remain deferred when applied to a `media.LazyImage`; calling `materialize` decodes pixels.

**Errors:** Invalid options or shapes can raise `TypeError` or `ValueError` while building or executing the operation. OpenCV or SciPy may report unsupported pixel data.

```python
from PIL import Image
from klygo import preprocessing as p, media
image = Image.new('RGB', (64, 48), (120, 80, 40))
operation = p.sobel()
result = operation(image)
print(operation.name, type(result).__name__)
```

Run [the standalone example](../../../examples/preprocessing/sobel.py) and see the [module index](../README.md).


## Execution contract

Pixel operations use NumPy/OpenCV/SciPy and return NumPy pixels when evaluated eagerly. LazyImage inputs retain deferred execution. uint8-only operations reject float arrays; numeric operations preserve explicit float ranges. Geometry traces use actual rounded dimensions.

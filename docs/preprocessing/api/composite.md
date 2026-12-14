# `preprocessing.composite`

Defined in `transforms.py`.

```python
preprocessing.composite(foreground: 'Any', background: 'Any', mask: 'Any') -> 'Operation'
```

Build a composite image preprocessing operation.

**Parameters**

- `foreground` (Any): Value passed to the operation or evaluator.
- `background` (Any): Value passed to the operation or evaluator.
- `mask` (Any): Mask image.

**Returns and effects:** Operation. Image operations remain deferred when applied to a `media.LazyImage`; calling `materialize` decodes pixels.

**Errors:** Invalid options or shapes can raise `TypeError` or `ValueError` while building or executing the operation. OpenCV or SciPy may report unsupported pixel data.

```python
from PIL import Image
from klygo import preprocessing as p, media
image = Image.new('RGB', (64, 48), (120, 80, 40))
operation = p.composite(image, Image.new("RGB", image.size, "blue"), Image.new("L", image.size, 128))
result = operation(image)
print(operation.name, type(result).__name__)
```

Run [the standalone example](../../../examples/preprocessing/composite.py) and see the [module index](../README.md).


## Execution contract

Pixel operations use NumPy/OpenCV/SciPy and return NumPy pixels when evaluated eagerly. LazyImage inputs retain deferred execution. uint8-only operations reject float arrays; numeric operations preserve explicit float ranges. Geometry traces use actual rounded dimensions.

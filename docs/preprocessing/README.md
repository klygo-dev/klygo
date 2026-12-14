# Image preprocessing

Lazy image operations executed with NumPy, OpenCV and SciPy. Pillow is used at image I/O boundaries. Native model Input Hooks own tensor conversion and device placement.

The transforms module exports 66 operations; removed transforms and aliases have no compatibility exports.

```python
from PIL import Image
from klygo import media, preprocessing as p

image = media.load(Image.new("RGB", (53, 31), "red"))[0]
processed = p.compose(p.resize((40, 24)), p.letterbox((40, 40)))(image)
pixels = p.materialize(processed, output="array")
print(pixels.shape, p.get_trace(processed))
```

Geometry traces use actual rounded dimensions. Float numeric operations preserve their range; uint8-only operations reject other dtypes. Seed operations use an isolated NumPy generator. Cast/rescale multichannel float pixels explicitly before exporting to PIL.

## Guides

[Overview](../../tutorials/preprocessing/Document_Preprocessing_Overview.ipynb)

## Core

Implemented in `core.py`.

[Tutorial](../../tutorials/preprocessing/Document_Preprocessing_Core.ipynb)

| API | Example |
| --- | --- |
| [`Operation`](api/Operation.md) | [Run](../../examples/preprocessing/Operation.py) |
| [`Compose`](api/Compose.md) | [Run](../../examples/preprocessing/Compose.py) |
| [`Metric`](api/Metric.md) | [Run](../../examples/preprocessing/Metric.py) |
| [`Predicate`](api/Predicate.md) | [Run](../../examples/preprocessing/Predicate.py) |
| [`compose`](api/Compose.md) | [Run](../../examples/preprocessing/Compose.py) |
| [`apply`](api/apply.md) | [Run](../../examples/preprocessing/apply.py) |
| [`materialize`](api/materialize.md) | [Run](../../examples/preprocessing/materialize.py) |
| [`inspect`](api/inspect.md) | [Run](../../examples/preprocessing/inspect.py) |
| [`optimize`](api/optimize.md) | [Run](../../examples/preprocessing/optimize.py) |
| [`custom`](api/custom.md) | [Run](../../examples/preprocessing/custom.py) |
| [`register`](api/register.md) | [Run](../../examples/preprocessing/register.py) |
| [`execute_pipeline`](api/execute_pipeline.md) | [Run](../../examples/preprocessing/execute_pipeline.py) |
| [`all_of`](api/all_of.md) | [Run](../../examples/preprocessing/all_of.py) |
| [`any_of`](api/any_of.md) | [Run](../../examples/preprocessing/any_of.py) |
| [`not_`](api/not_.md) | [Run](../../examples/preprocessing/not_.py) |
| [`between`](api/between.md) | [Run](../../examples/preprocessing/between.py) |

## Transforms

Implemented in `transforms.py`.

[Tutorial](../../tutorials/preprocessing/Document_Preprocessing_Transforms.ipynb)

| API | Example |
| --- | --- |
| [`crop`](api/crop.md) | [Run](../../examples/preprocessing/crop.py) |
| [`center_crop`](api/center_crop.md) | [Run](../../examples/preprocessing/center_crop.py) |
| [`resize`](api/resize.md) | [Run](../../examples/preprocessing/resize.py) |
| [`fit`](api/fit.md) | [Run](../../examples/preprocessing/fit.py) |
| [`letterbox`](api/letterbox.md) | [Run](../../examples/preprocessing/letterbox.py) |
| [`pad`](api/pad.md) | [Run](../../examples/preprocessing/pad.py) |
| [`flip`](api/flip.md) | [Run](../../examples/preprocessing/flip.py) |
| [`rotate`](api/rotate.md) | [Run](../../examples/preprocessing/rotate.py) |
| [`affine`](api/affine.md) | [Run](../../examples/preprocessing/affine.py) |
| [`perspective`](api/perspective.md) | [Run](../../examples/preprocessing/perspective.py) |
| [`tile`](api/tile.md) | [Run](../../examples/preprocessing/tile.py) |
| [`convert_color`](api/convert_color.md) | [Run](../../examples/preprocessing/convert_color.py) |
| [`grayscale`](api/grayscale.md) | [Run](../../examples/preprocessing/grayscale.py) |
| [`remove_alpha`](api/remove_alpha.md) | [Run](../../examples/preprocessing/remove_alpha.py) |
| [`brightness`](api/brightness.md) | [Run](../../examples/preprocessing/brightness.py) |
| [`contrast`](api/contrast.md) | [Run](../../examples/preprocessing/contrast.py) |
| [`saturation`](api/saturation.md) | [Run](../../examples/preprocessing/saturation.py) |
| [`hue`](api/hue.md) | [Run](../../examples/preprocessing/hue.py) |
| [`gamma`](api/gamma.md) | [Run](../../examples/preprocessing/gamma.py) |
| [`temperature`](api/temperature.md) | [Run](../../examples/preprocessing/temperature.py) |
| [`tint`](api/tint.md) | [Run](../../examples/preprocessing/tint.py) |
| [`white_balance`](api/white_balance.md) | [Run](../../examples/preprocessing/white_balance.py) |
| [`autocontrast`](api/autocontrast.md) | [Run](../../examples/preprocessing/autocontrast.py) |
| [`equalize`](api/equalize.md) | [Run](../../examples/preprocessing/equalize.py) |
| [`clahe`](api/clahe.md) | [Run](../../examples/preprocessing/clahe.py) |
| [`invert`](api/invert.md) | [Run](../../examples/preprocessing/invert.py) |
| [`solarize`](api/solarize.md) | [Run](../../examples/preprocessing/solarize.py) |
| [`posterize`](api/posterize.md) | [Run](../../examples/preprocessing/posterize.py) |
| [`box_blur`](api/box_blur.md) | [Run](../../examples/preprocessing/box_blur.py) |
| [`gaussian_blur`](api/gaussian_blur.md) | [Run](../../examples/preprocessing/gaussian_blur.py) |
| [`median_blur`](api/median_blur.md) | [Run](../../examples/preprocessing/median_blur.py) |
| [`bilateral_filter`](api/bilateral_filter.md) | [Run](../../examples/preprocessing/bilateral_filter.py) |
| [`sharpen`](api/sharpen.md) | [Run](../../examples/preprocessing/sharpen.py) |
| [`unsharp_mask`](api/unsharp_mask.md) | [Run](../../examples/preprocessing/unsharp_mask.py) |
| [`denoise`](api/denoise.md) | [Run](../../examples/preprocessing/denoise.py) |
| [`convolve`](api/convolve.md) | [Run](../../examples/preprocessing/convolve.py) |
| [`threshold`](api/threshold.md) | [Run](../../examples/preprocessing/threshold.py) |
| [`adaptive_threshold`](api/adaptive_threshold.md) | [Run](../../examples/preprocessing/adaptive_threshold.py) |
| [`otsu_threshold`](api/otsu_threshold.md) | [Run](../../examples/preprocessing/otsu_threshold.py) |
| [`triangle_threshold`](api/triangle_threshold.md) | [Run](../../examples/preprocessing/triangle_threshold.py) |
| [`morphology`](api/morphology.md) | [Run](../../examples/preprocessing/morphology.py) |
| [`canny`](api/canny.md) | [Run](../../examples/preprocessing/canny.py) |
| [`sobel`](api/sobel.md) | [Run](../../examples/preprocessing/sobel.py) |
| [`scharr`](api/scharr.md) | [Run](../../examples/preprocessing/scharr.py) |
| [`laplacian`](api/laplacian.md) | [Run](../../examples/preprocessing/laplacian.py) |
| [`cast`](api/cast.md) | [Run](../../examples/preprocessing/cast.py) |
| [`rescale`](api/rescale.md) | [Run](../../examples/preprocessing/rescale.py) |
| [`normalize`](api/normalize.md) | [Run](../../examples/preprocessing/normalize.py) |
| [`clamp`](api/clamp.md) | [Run](../../examples/preprocessing/clamp.py) |
| [`apply_mask`](api/apply_mask.md) | [Run](../../examples/preprocessing/apply_mask.py) |
| [`composite`](api/composite.md) | [Run](../../examples/preprocessing/composite.py) |
| [`blend`](api/blend.md) | [Run](../../examples/preprocessing/blend.py) |
| [`add`](api/add.md) | [Run](../../examples/preprocessing/add.py) |
| [`subtract`](api/subtract.md) | [Run](../../examples/preprocessing/subtract.py) |
| [`difference`](api/difference.md) | [Run](../../examples/preprocessing/difference.py) |
| [`multiply`](api/multiply.md) | [Run](../../examples/preprocessing/multiply.py) |
| [`alpha_composite`](api/alpha_composite.md) | [Run](../../examples/preprocessing/alpha_composite.py) |
| [`random_apply`](api/random_apply.md) | [Run](../../examples/preprocessing/random_apply.py) |
| [`random_choice`](api/random_choice.md) | [Run](../../examples/preprocessing/random_choice.py) |
| [`random_crop`](api/random_crop.md) | [Run](../../examples/preprocessing/random_crop.py) |
| [`random_resize`](api/random_resize.md) | [Run](../../examples/preprocessing/random_resize.py) |
| [`random_flip`](api/random_flip.md) | [Run](../../examples/preprocessing/random_flip.py) |
| [`random_rotate`](api/random_rotate.md) | [Run](../../examples/preprocessing/random_rotate.py) |
| [`color_jitter`](api/color_jitter.md) | [Run](../../examples/preprocessing/color_jitter.py) |
| [`random_erasing`](api/random_erasing.md) | [Run](../../examples/preprocessing/random_erasing.py) |
| [`seed`](api/seed.md) | [Run](../../examples/preprocessing/seed.py) |

## Metrics

Implemented in `metrics.py`.

[Tutorial](../../tutorials/preprocessing/Document_Preprocessing_Metrics.ipynb)

| API | Example |
| --- | --- |
| [`brightness_score`](api/brightness_score.md) | [Run](../../examples/preprocessing/brightness_score.py) |
| [`contrast_score`](api/contrast_score.md) | [Run](../../examples/preprocessing/contrast_score.py) |
| [`sharpness_score`](api/sharpness_score.md) | [Run](../../examples/preprocessing/sharpness_score.py) |
| [`blur_score`](api/blur_score.md) | [Run](../../examples/preprocessing/blur_score.py) |
| [`entropy_score`](api/entropy_score.md) | [Run](../../examples/preprocessing/entropy_score.py) |
| [`noise_score`](api/noise_score.md) | [Run](../../examples/preprocessing/noise_score.py) |
| [`exposure_score`](api/exposure_score.md) | [Run](../../examples/preprocessing/exposure_score.py) |
| [`motion_score`](api/motion_score.md) | [Run](../../examples/preprocessing/motion_score.py) |
| [`similarity_score`](api/similarity_score.md) | [Run](../../examples/preprocessing/similarity_score.py) |
| [`perceptual_hash`](api/perceptual_hash.md) | [Run](../../examples/preprocessing/perceptual_hash.py) |
| [`histogram`](api/histogram.md) | [Run](../../examples/preprocessing/histogram.py) |
| [`mean`](api/mean.md) | [Run](../../examples/preprocessing/mean.py) |
| [`std`](api/std.md) | [Run](../../examples/preprocessing/std.py) |
| [`min_max`](api/min_max.md) | [Run](../../examples/preprocessing/min_max.py) |
| [`percentile`](api/percentile.md) | [Run](../../examples/preprocessing/percentile.py) |

## Trace

Implemented in `trace.py`.

[Tutorial](../../tutorials/preprocessing/Document_Preprocessing_Trace.ipynb)

| API | Example |
| --- | --- |
| [`get_trace`](api/get_trace.md) | [Run](../../examples/preprocessing/get_trace.py) |
| [`original_size`](api/original_size.md) | [Run](../../examples/preprocessing/original_size.py) |
| [`processed_size`](api/processed_size.md) | [Run](../../examples/preprocessing/processed_size.py) |
| [`restore_boxes`](api/restore_boxes.md) | [Run](../../examples/preprocessing/restore_boxes.py) |
| [`clear_trace`](api/clear_trace.md) | [Run](../../examples/preprocessing/clear_trace.py) |

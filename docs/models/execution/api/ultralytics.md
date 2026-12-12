# Ultralytics native execution

YOLO and YOLO-World own predictor reuse and native result conversion.

The former `klygo.models.backend.ultralytics` import has been removed. Use a registered
model through `models.load`, or define a `models.Detector` subclass that owns
its native framework calls. Return standardized frames using
`outputs.build_detections(images, formatted, names=self.names)`.

Use the existing hooks for conversion and native model APIs for placement.
[Benchmark runtime inspection](common.md) selects native synchronization without
exposing a models.runtime namespace.

See [execution responsibilities and prediction sessions](../README.md),
[Detector](../../api/Detector.md), and the
[four-framework smoke workflow](../../../integration/native-execution-smoke.md).

Requested dtype is applied to model weights at load time through `.to()`.
Klygo does not override native predictor precision defaults or re-inject device
and precision arguments during prediction. Ultralytics may choose a different
inference dtype, including float32. `dtype=None` preserves native defaults.

YOLO-World prepares the vocabulary once per prediction and calls native
`set_classes` when the ordered classes change. Managed and native use the Klygo
reader. Hybrid and raw use the Ultralytics reader and accept its streaming flag
through `predict(stream=True)`. Hybrid decodes the original-pixel Results into
Klygo detections. Finish or close any stream before changing classes or starting
another prediction on the same instance.

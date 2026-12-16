"""Stage 2: Native TensorFlow SSD SavedModel and Klygo inference verification for all 4 variants."""

import json

import numpy as np
from PIL import Image, ImageDraw
import tensorflow as tf

from klygo import files, media, models

SLUG = "16-tensorflow-ssd-mobilenet-v2"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "tensorflow/ssd-mobilenet-v2-320-coco",
    "tensorflow/ssd-mobilenet-v2-fpnlite-320-coco",
    "tensorflow/ssd-mobilenet-v2-fpnlite-640-coco",
    "tensorflow/ssd-mobilenet-v1-fpn-640-coco",
)


def _make_sample_image(path):
    files.mkdir(path.parent)
    img = Image.new("RGB", (320, 320), (30, 40, 55))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 50, 150, 170), fill=(220, 50, 50))
    draw.rectangle((170, 140, 280, 260), fill=(50, 200, 70))
    media.save(path, img, overwrite=True, verbose=False)
    return path


def main() -> None:
    files.mkdir(RUN_ROOT)
    sample_a = _make_sample_image(RUN_ROOT / "infer_sample_a.png")
    sample_b = _make_sample_image(RUN_ROOT / "infer_sample_b.png")
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"

    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    # 1. Native TensorFlow SavedModel signature vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img])
    native_out = detector.signature(**native_inputs)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=1, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert np.allclose(raw_out["detection_boxes"].numpy(), native_out["detection_boxes"].numpy(), atol=1e-4)
    assert np.allclose(raw_out["detection_scores"].numpy(), native_out["detection_scores"].numpy(), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert isinstance(native_mode_out, dict) and "detection_boxes" in native_mode_out
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native PIL draw and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = pil_img.size
    for box in native_out["detection_boxes"].numpy()[0][:3]:
        ymin, xmin, ymax, xmax = box
        draw.rectangle([xmin * w, ymin * h, xmax * w, ymax * h], outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify remaining 3 registered variants
    variants_checked = {rep_id: "PASS"}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, device=device)
        out_v = det_v.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
        assert len(out_v) == 1
        variants_checked[variant_id] = "PASS"
        del det_v

    result = {
        "model_id": rep_id,
        "device": device,
        "variants_passed": len(variants_checked),
        "variants_total": len(ALL_VARIANTS),
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=1", "stream", "packed"],
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

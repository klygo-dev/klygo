"""Stage 2: Native KerasCV YOLOv8-M and Klygo inference verification."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import numpy as np
from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "08-keras-cv-yolov8"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
MODEL_ID = "keras-cv/yolo-v8-m-pascalvoc"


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
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    detector = models.load(MODEL_ID, device=device)
    detector.warmup()

    # 1. Native KerasCV forward vs Klygo raw/hybrid/native/managed/batch/stream/packed
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_inputs = detector.input_hook([pil_img])
    native_out = detector.model(native_inputs, training=False)

    raw_out = detector.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", threshold=0.05, verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert np.allclose(ops.convert_to_numpy(raw_out["boxes"]), ops.convert_to_numpy(native_out["boxes"]), atol=1e-4)
    assert np.allclose(ops.convert_to_numpy(raw_out["classes"]), ops.convert_to_numpy(native_out["classes"]), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert isinstance(native_mode_out, dict) and "boxes" in native_mode_out
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native decoded visualization and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    decoded = detector.model.decode_predictions(native_out, native_inputs)
    boxes = ops.convert_to_numpy(decoded["boxes"])[0]
    confs = ops.convert_to_numpy(decoded["confidence"])[0]
    sx = pil_img.size[0] / detector.image_size[1]
    sy = pil_img.size[1] / detector.image_size[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box, conf in zip(boxes[:3], confs[:3]):
        if conf > 0:
            x1, y1, x2, y2 = box
            draw.rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=(255, 215, 0), width=2)
    media.save(native_vis_path, canvas, overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    result = {
        "model_id": MODEL_ID,
        "device": device,
        "keras_backend": keras.backend.backend(),
        "variants_passed": 1,
        "variants_total": 1,
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=2", "stream", "packed"],
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

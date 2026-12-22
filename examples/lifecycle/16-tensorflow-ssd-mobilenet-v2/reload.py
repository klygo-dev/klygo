"""Stage 5: Fresh-process reload verification from run directory and exported/saved_model."""

import json

import numpy as np
from PIL import ImageDraw
import tensorflow as tf

from klygo import files, media, models

SLUG = "16-tensorflow-ssd-mobilenet-v2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "tensorflow/ssd-mobilenet-v2-320-coco"


def main() -> None:
    device = "/GPU:0" if tf.config.list_physical_devices("GPU") else "/CPU:0"
    saved_model_dir = TRAIN_OUTPUT / "exported" / "saved_model"
    assert files.is_file(saved_model_dir / "saved_model.pb")

    expected_names = {1: "red_object", 2: "green_object"}
    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_export = models.load(MODEL_ID, weights=saved_model_dir, class_names=expected_names, device=device)

    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_export.names == expected_names, f"Unexpected names from saved_model: {det_export.names}"

    # Native TensorFlow SavedModel reload parity check
    native_loaded = tf.saved_model.load(str(saved_model_dir))
    native_sig = native_loaded.signatures["serving_default"]
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_dir.input_hook([pil_img])
    native_out = native_sig(**native_inputs)

    klygo_native_dir = det_dir.predict(pil_img, native=True, threshold=0.05, verbose=False)[0]
    klygo_native_export = det_export.predict(pil_img, native=True, threshold=0.05, verbose=False)[0]
    assert np.allclose(klygo_native_dir["detection_boxes"].numpy(), native_out["detection_boxes"][0].numpy(), atol=1e-4)
    assert np.allclose(klygo_native_export["detection_boxes"].numpy(), native_out["detection_boxes"][0].numpy(), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = pil_img.size
    for box in native_out["detection_boxes"].numpy()[0][:2]:
        ymin, xmin, ymax, xmax = box
        draw.rectangle([xmin * w, ymin * h, xmax * w, ymax * h], outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist_saved_model", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "exported/saved_model"],
        "dir_matches_native": True,
        "export_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

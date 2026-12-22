"""Stage 5: Fresh-process reload verification from run directory, best.keras, and last.keras."""

import json
import os

os.environ["KERAS_BACKEND"] = "torch"

import keras
from keras import ops
import keras_hub  # noqa: F401
import numpy as np
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "10-keras-hub-dfine"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "keras-hub/dfine-nano-coco"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_path = TRAIN_OUTPUT / "best.keras"
    last_path = TRAIN_OUTPUT / "last.keras"
    assert files.is_file(best_path) and files.is_file(last_path)

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_path, device=device)
    det_last = models.load(MODEL_ID, weights=last_path, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.keras: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.keras: {det_last.names}"

    # Native KerasHub reload parity check
    native_model = keras.saving.load_model(best_path, compile=False)
    native_model.to(device)
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_best.input_hook([pil_img])
    native_out = native_model(native_inputs, training=False)

    klygo_native_dir = det_dir.predict(pil_img, native=True, threshold=0.05, verbose=False)[0]
    klygo_native_best = det_best.predict(pil_img, native=True, threshold=0.05, verbose=False)[0]
    for key in native_out:
        if hasattr(native_out[key], "shape"):
            assert np.allclose(ops.convert_to_numpy(klygo_native_dir[key]), ops.convert_to_numpy(native_out[key][0]), atol=1e-4)
            assert np.allclose(ops.convert_to_numpy(klygo_native_best[key]), ops.convert_to_numpy(native_out[key][0]), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    decoded = native_model.decode_predictions(native_out, native_inputs)
    boxes = ops.convert_to_numpy(decoded["boxes"])[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in boxes[:2]:
        x1, y1, x2, y2 = box
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.keras", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "best.keras", "last.keras"],
        "dir_matches_native": True,
        "best_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

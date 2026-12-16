"""Stage 5: Fresh-process reload verification from run directory and checkpoints."""

import json

from PIL import Image
import torch
from ultralytics import YOLO

from klygo import files, media, models

SLUG = "03-ultralytics-yolo"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "ultralytics/yolo11n"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_pt = TRAIN_OUTPUT / "weights" / "best.pt"
    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_pt, device=device)
    det_last = models.load(MODEL_ID, weights=last_pt, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pt: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.pt: {det_last.names}"

    # Native Ultralytics reload parity check
    native_model = YOLO(str(best_pt))
    native_out = native_model.predict(str(TEST_IMAGE), device=device, verbose=False)
    klygo_raw_dir = det_dir.predict(str(TEST_IMAGE), mode="raw", verbose=False)
    klygo_raw_best = det_best.predict(str(TEST_IMAGE), mode="raw", verbose=False)
    assert torch.allclose(klygo_raw_dir[0].boxes.xyxy.cpu(), native_out[0].boxes.xyxy.cpu(), atol=1e-4)
    assert torch.allclose(klygo_raw_best[0].boxes.xyxy.cpu(), native_out[0].boxes.xyxy.cpu(), atol=1e-4)

    # Visualization check (native .plot() + Klygo save())
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)
    native_bgr = native_out[0].plot()
    media.save(native_vis, Image.fromarray(native_bgr[:, :, ::-1]), overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size[0] > 0
    assert media.to_pil(media.load(native_vis)[0]).size[0] > 0

    # Negative check: missing checkpoint must raise
    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pt", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None, "Expected error when loading missing weights path"

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "weights/best.pt", "weights/last.pt"],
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

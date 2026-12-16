"""Stage 5: Fresh-process reload verification for trained YOLO-World vocabulary and prompt contract."""

import json

from PIL import Image
import torch
from ultralytics import YOLOWorld

from klygo import files, media, models

SLUG = "04-ultralytics-yolo-world"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "ultralytics/yolov8s-worldv2"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_pt = TRAIN_OUTPUT / "weights" / "best.pt"
    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_pt, device=device)
    det_last = models.load(MODEL_ID, weights=last_pt, device=device)

    expected_vocab = ["red_object", "green_object"]
    assert det_dir.metadata["model"]["default_classes"] == expected_vocab
    assert list(det_dir.model.names.values()) == expected_vocab
    assert list(det_best.model.names.values()) == expected_vocab
    assert list(det_last.model.names.values()) == expected_vocab

    # Native reload parity check (using trained default vocabulary without explicit prompt)
    native_model = YOLOWorld(str(best_pt))
    native_out = native_model.predict(str(TEST_IMAGE), device=device, verbose=False)
    klygo_raw_dir = det_dir.predict(str(TEST_IMAGE), mode="raw", verbose=False)
    assert torch.allclose(klygo_raw_dir[0].boxes.xyxy.cpu(), native_out[0].boxes.xyxy.cpu(), atol=1e-4)

    # Visualization + explicit prompt check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    managed_prompted = det_best.predict(TEST_IMAGE, prompt=["red_object"], mode="managed", threshold=0.0, verbose=False)
    assert len(managed) == 1 and len(managed_prompted) == 1

    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)
    native_bgr = native_out[0].plot()
    media.save(native_vis, Image.fromarray(native_bgr[:, :, ::-1]), overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size[0] > 0
    assert media.to_pil(media.load(native_vis)[0]).size[0] > 0

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pt", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "default_classes": det_dir.metadata["model"]["default_classes"],
        "native_model_names": det_dir.model.names,
        "artifacts_verified": ["run_dir", "weights/best.pt", "weights/last.pt"],
        "dir_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

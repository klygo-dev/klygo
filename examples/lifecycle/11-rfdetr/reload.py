"""Stage 5: Fresh-process reload verification from run directory and best .pth checkpoint."""

import json

import numpy as np
from PIL import ImageDraw
from rfdetr import RFDETRNano
import torch

from klygo import files, media, models

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "rfdetr/nano"


def _unwrap_sv(out):
    return out[0] if isinstance(out, (list, tuple)) else out


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    meta = files.load(TRAIN_OUTPUT / "klygo-checkpoint.json", verbose=False)
    architecture = meta["model_config"]

    best_candidates = (
        TRAIN_OUTPUT / "checkpoint_best_total.pth",
        TRAIN_OUTPUT / "checkpoint_best_regular.pth",
        TRAIN_OUTPUT / "checkpoint_best_ema.pth",
        TRAIN_OUTPUT / "checkpoint.pth",
    )
    best_path = next((p for p in best_candidates if files.is_file(p)), None)
    assert best_path is not None, f"Missing best checkpoint in {TRAIN_OUTPUT}"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_path, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pth: {det_best.names}"

    # Native RF-DETR reload parity check
    native_model = RFDETRNano(pretrain_weights=str(best_path), device=device, **architecture)
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_out = _unwrap_sv(native_model.predict([pil_img], threshold=0.05))
    klygo_raw_dir = _unwrap_sv(det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False))
    klygo_raw_best = _unwrap_sv(det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False))

    assert np.allclose(klygo_raw_dir.xyxy, native_out.xyxy, atol=1e-4)
    assert np.allclose(klygo_raw_best.xyxy, native_out.xyxy, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in native_out.xyxy[:2]:
        draw.rectangle(box.tolist(), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pth", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", best_path.name],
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

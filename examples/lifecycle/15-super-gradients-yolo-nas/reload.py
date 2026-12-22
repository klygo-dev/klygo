"""Stage 5: Fresh-process reload verification from run directory and ckpt_best.pth."""

import json

import numpy as np
from PIL import ImageDraw
from super_gradients.training import models as sg_models
import torch

from klygo import files, media, models

SLUG = "15-super-gradients-yolo-nas"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "super-gradients/yolo-nas-s"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    resume_info = files.load(BASE_ROOT / "runs" / "resume_result.json", verbose=False)
    run_dir = files.path(resume_info["run_dir"])
    best_path = files.path(resume_info["checkpoint"])
    assert files.is_file(best_path)

    det_dir = models.load(MODEL_ID, weights=run_dir, device=device)
    det_best = models.load(MODEL_ID, weights=best_path, num_classes=2, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from {best_path.name}: {det_best.names}"

    # Native SuperGradients reload parity check
    native_model = sg_models.get("yolo_nas_s", num_classes=2, checkpoint_path=str(best_path)).to(device).eval()
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_out = native_model.predict([pil_img], conf=0.05)
    klygo_native_dir = det_dir.predict(pil_img, native=True, threshold=0.05, verbose=False)
    klygo_native_best = det_best.predict(pil_img, native=True, threshold=0.05, verbose=False)

    n_pred = (native_out if hasattr(native_out, "prediction") else native_out[0]).prediction
    d_pred = (klygo_native_dir if hasattr(klygo_native_dir, "prediction") else klygo_native_dir[0]).prediction
    b_pred = (klygo_native_best if hasattr(klygo_native_best, "prediction") else klygo_native_best[0]).prediction
    assert np.allclose(d_pred.bboxes_xyxy, n_pred.bboxes_xyxy, atol=1e-4)
    assert np.allclose(b_pred.bboxes_xyxy, n_pred.bboxes_xyxy, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_pred.bboxes_xyxy[:2]:
        draw.rectangle(box.tolist(), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pth", num_classes=2, device=device)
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

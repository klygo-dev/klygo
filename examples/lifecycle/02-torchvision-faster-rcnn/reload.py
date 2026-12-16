"""Stage 5: Fresh-process reload verification from run directory and checkpoints."""

import json

import numpy as np
from PIL import Image
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
from torchvision.utils import draw_bounding_boxes

from klygo import files, media, models

SLUG = "02-torchvision-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_ckpt = TRAIN_OUTPUT / "weights" / "best.pth"
    last_ckpt = TRAIN_OUTPUT / "weights" / "last.pth"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(MODEL_ID, weights=best_ckpt, device=device)
    det_last = models.load(MODEL_ID, weights=last_ckpt, device=device)

    expected_names = {1: "red_object", 2: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pth: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.pth: {det_last.names}"
    assert det_dir.model.roi_heads.box_predictor.cls_score.out_features == 3

    # Native Torchvision reload parity check
    raw_ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    native_model = fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=None,
        weights_backbone=None,
        num_classes=3,
        **raw_ckpt["model_config"],
    )
    native_model.load_state_dict(raw_ckpt["state_dict"])
    native_model.to(device).eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    tensors = det_dir.input_hook([pil_img], model=det_dir.model)
    with torch.no_grad():
        native_out = native_model(tensors)
    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", verbose=False)
    klygo_raw_best = det_best.predict(pil_img, mode="raw", verbose=False)
    assert torch.allclose(klygo_raw_dir[0]["boxes"], native_out[0]["boxes"], atol=1e-4)
    assert torch.allclose(klygo_raw_best[0]["boxes"], native_out[0]["boxes"], atol=1e-4)

    # Managed inference & visualization
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.0, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    img_u8 = torch.from_numpy(np.asarray(pil_img)).permute(2, 0, 1)
    boxes_top = native_out[0]["boxes"][:2].detach().cpu()
    drawn = draw_bounding_boxes(img_u8, boxes_top, width=2) if len(boxes_top) > 0 else img_u8
    media.save(native_vis, Image.fromarray(drawn.permute(1, 2, 0).numpy()), overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    # Negative check: missing checkpoint must raise (never fall back to DEFAULT pretrained)
    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pth", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None, "Expected error when loading missing weights path"

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "head_out_features": det_dir.model.roi_heads.box_predictor.cls_score.out_features,
        "artifacts_verified": ["run_dir", "weights/best.pth", "weights/last.pth"],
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

"""Stage 5: Fresh-process reload verification from run directory and checkpoints."""

import json

from PIL import ImageDraw
import torch

from klygo import files, media, models
from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2

SLUG = "01-torch-tiny-yolov2"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    best_ckpt = TRAIN_OUTPUT / "weights" / "best.pth"
    last_ckpt = TRAIN_OUTPUT / "weights" / "last.pth"

    # 1. Reload from run directory (auto-resolves best.pth and names without manual class_names)
    det_dir = models.load("torch/tiny-yolov2-voc", weights=TRAIN_OUTPUT, device=device)
    det_best = models.load("torch/tiny-yolov2-voc", weights=best_ckpt, device=device)
    det_last = models.load("torch/tiny-yolov2-voc", weights=last_ckpt, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pth: {det_best.names}"
    assert det_last.names == expected_names, f"Unexpected names from last.pth: {det_last.names}"

    # 2. Native PyTorch reload from best.pth and parity check with Klygo reload
    raw_ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=True)
    native_model = TinyYOLOV2(**raw_ckpt["model_config"])
    native_model.load_state_dict(raw_ckpt["state_dict"])
    native_model.to(device).eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    inputs = det_dir.input_hook([pil_img], model=det_dir.model)
    with torch.no_grad():
        native_out = native_model(inputs)
    klygo_native_dir = torch.stack(det_dir.predict(pil_img, native=True, verbose=False))
    klygo_native_best = torch.stack(det_best.predict(pil_img, native=True, verbose=False))
    assert torch.allclose(klygo_native_dir, native_out, atol=1e-5)
    assert torch.allclose(klygo_native_best, native_out, atol=1e-5)

    # 3. Managed inference & visualization after reload
    managed = det_dir.predict(TEST_IMAGE, threshold=0.0, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    dense = native_out[0].detach().cpu()
    top_idx = dense[:, 4:].max(dim=-1).values.argsort(descending=True)[:2]
    for idx in top_idx.tolist():
        x1, y1, x2, y2 = dense[idx, :4].tolist()
        draw.rectangle((x1 * w, y1 * h, x2 * w, y2 * h), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    # 4. Negative check: missing checkpoint must raise (never silently fall back to random init)
    missing_error = None
    try:
        models.load("torch/tiny-yolov2-voc", weights=BASE_ROOT / "runs" / "does_not_exist.pth", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None, "Expected error when loading missing weights path"

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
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

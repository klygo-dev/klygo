"""Stage 5: Fresh-process reload verification from run directory and epoch_2.pth."""

import json

from mmdet.apis import DetInferencer
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "13-mmdet-rtmdet"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "mmdet/rtmdet-tiny"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg_path = TRAIN_OUTPUT / "training_config.py"
    epoch_ckpt = TRAIN_OUTPUT / "epoch_2.pth"
    assert files.is_file(cfg_path) and files.is_file(epoch_ckpt)

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_epoch = models.load(MODEL_ID, weights=epoch_ckpt, model_config=cfg_path, device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_epoch.names == expected_names, f"Unexpected names from epoch_2.pth: {det_epoch.names}"

    # Native MMDetection reload parity check
    native_inf = DetInferencer(
        model=str(cfg_path),
        weights=str(epoch_ckpt),
        device=device,
        show_progress=False,
    )
    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_epoch.input_hook([pil_img])
    with torch.no_grad():
        native_out = native_inf.model.test_step(native_inputs)

    klygo_raw_epoch = det_epoch.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    n_inst = native_out[0].pred_instances.cpu()
    r_inst = klygo_raw_epoch[0].pred_instances.cpu()
    assert torch.allclose(r_inst.bboxes, n_inst.bboxes, atol=1e-4)
    assert torch.allclose(r_inst.scores, n_inst.scores, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_inst.bboxes[:2].tolist():
        draw.rectangle(box, outline=(0, 255, 255), width=2)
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
        "artifacts_verified": ["run_dir", "epoch_2.pth"],
        "epoch_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

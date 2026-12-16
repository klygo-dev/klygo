"""Stage 5: Fresh-process reload verification from run directory and model_final.pth."""

import json

from detectron2.checkpoint import DetectionCheckpointer
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from PIL import ImageDraw
import torch

from klygo import files, media, models

SLUG = "12-detectron2-faster-rcnn"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "detectron2/faster-rcnn-r50-fpn"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    final_path = TRAIN_OUTPUT / "model_final.pth"
    assert files.is_file(final_path)

    expected_names = {0: "red_object", 1: "green_object"}
    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_final = models.load(
        MODEL_ID,
        weights=final_path,
        model_config=TRAIN_OUTPUT / "training_config.yaml",
        class_names=expected_names,
        device=device,
    )

    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_final.names == expected_names, f"Unexpected names from model_final.pth: {det_final.names}"

    # Native Detectron2 reload parity check
    cfg = get_cfg()
    cfg.merge_from_file(str(TRAIN_OUTPUT / "training_config.yaml"))
    cfg.MODEL.DEVICE = device
    native_model = build_model(cfg)
    DetectionCheckpointer(native_model).load(str(final_path))
    native_model.eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_dir.input_hook([pil_img], model=native_model)
    with torch.no_grad():
        native_out = native_model(native_inputs)

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_final = det_final.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    n_inst = native_out[0]["instances"].to("cpu")
    assert torch.allclose(klygo_raw_dir[0]["instances"].to("cpu").pred_boxes.tensor, n_inst.pred_boxes.tensor, atol=1e-4)
    assert torch.allclose(klygo_raw_final[0]["instances"].to("cpu").pred_boxes.tensor, n_inst.pred_boxes.tensor, atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in n_inst.pred_boxes.tensor[:2].tolist():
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
        "artifacts_verified": ["run_dir", "model_final.pth"],
        "dir_matches_native": True,
        "final_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

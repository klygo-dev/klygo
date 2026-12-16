"""Stage 5: Fresh-process reload verification from run directory and best_model/model_final."""

import json

import numpy as np
import paddle
from PIL import ImageDraw
from ppdet.core.workspace import create, load_config
from ppdet.utils.checkpoint import load_weight

from klygo import files, media, models

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "custom_ppyoloe"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "paddledetection/ppyoloe-plus-s-coco"


def main() -> None:
    device = "gpu:0" if paddle.is_compiled_with_cuda() else "cpu"
    cfg_path = TRAIN_OUTPUT / "configs" / "klygo" / "custom_ppyoloe.yml"
    best_candidates = (TRAIN_OUTPUT / "best_model.pdparams", TRAIN_OUTPUT / "model_final.pdparams")
    best_path = next((p for p in best_candidates if files.is_file(p)), None)
    assert best_path is not None

    expected_names = {0: "red_object", 1: "green_object"}
    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_best = models.load(
        MODEL_ID,
        weights=best_path,
        model_config=str(cfg_path),
        class_names=expected_names,
        device=device,
    )

    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_best.names == expected_names, f"Unexpected names from best.pdparams: {det_best.names}"

    # Native PaddleDetection reload parity check
    paddle.set_device(device)
    cfg = load_config(str(cfg_path))
    native_model = create(cfg["architecture"])
    load_weight(native_model, str(best_path))
    native_model.eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = det_best.input_hook([pil_img], model=native_model)
    with paddle.no_grad():
        native_out = native_model(native_inputs)

    klygo_raw_best = det_best.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    assert np.allclose(klygo_raw_best["bbox"].numpy(), native_out["bbox"].numpy(), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for row in native_out["bbox"].numpy()[:2]:
        if len(row) >= 6 and row[1] > 0.05:
            draw.rectangle(row[2:6].tolist(), outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist.pdparams", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", best_path.name],
        "best_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

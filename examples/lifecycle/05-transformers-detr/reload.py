"""Stage 5: Fresh-process reload verification from run directory, export/, and checkpoint-*."""

import json

from PIL import ImageDraw
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from klygo import files, media, models

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
TEST_IMAGE = BASE_ROOT / "dataset_yolo" / "images" / "test" / "sample_0.png"
MODEL_ID = "huggingface/detr-resnet-50"


def main() -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    export_dir = TRAIN_OUTPUT / "export"
    checkpoints = sorted(p for p in files.list_entries(TRAIN_OUTPUT) if p.name.startswith("checkpoint-"))
    assert checkpoints, "Expected checkpoint-* directory"

    det_dir = models.load(MODEL_ID, weights=TRAIN_OUTPUT, device=device)
    det_export = models.load(MODEL_ID, weights=export_dir, device=device)
    det_ckpt = models.load(MODEL_ID, weights=checkpoints[-1], device=device)

    expected_names = {0: "red_object", 1: "green_object"}
    assert det_dir.names == expected_names, f"Unexpected names from run dir: {det_dir.names}"
    assert det_export.names == expected_names, f"Unexpected names from export/: {det_export.names}"
    assert det_ckpt.names == expected_names, f"Unexpected names from checkpoint: {det_ckpt.names}"

    # Native Transformers reload parity check
    native_proc = AutoImageProcessor.from_pretrained(str(export_dir))
    native_model = AutoModelForObjectDetection.from_pretrained(str(export_dir)).to(device).eval()

    pil_img = media.to_pil(media.load(TEST_IMAGE)[0])
    native_inputs = native_proc(images=[pil_img], return_tensors="pt").to(device)
    with torch.no_grad():
        native_out = native_model(**native_inputs)
    native_pp = native_proc.post_process_object_detection(
        native_out, threshold=0.05, target_sizes=[pil_img.size[::-1]]
    )

    klygo_raw_dir = det_dir.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    klygo_raw_export = det_export.predict(pil_img, mode="raw", threshold=0.05, verbose=False)
    assert torch.allclose(klygo_raw_dir[0]["boxes"].cpu(), native_pp[0]["boxes"].cpu(), atol=1e-4)
    assert torch.allclose(klygo_raw_export[0]["boxes"].cpu(), native_pp[0]["boxes"].cpu(), atol=1e-4)

    # Visualization check
    managed = det_dir.predict(TEST_IMAGE, mode="managed", threshold=0.05, verbose=False)
    klygo_vis = BASE_ROOT / "runs" / "reload_klygo.png"
    native_vis = BASE_ROOT / "runs" / "reload_native.png"
    managed[0].save(klygo_vis, overwrite=True)

    pp = native_proc.post_process_object_detection(native_out, threshold=0.05, target_sizes=[pil_img.size[::-1]])[0]
    canvas = pil_img.copy()
    draw = ImageDraw.Draw(canvas)
    for box in pp["boxes"][:2].detach().cpu().tolist():
        draw.rectangle(box, outline=(0, 255, 255), width=2)
    media.save(native_vis, canvas, overwrite=True, verbose=False)
    assert media.to_pil(media.load(klygo_vis)[0]).size == pil_img.size
    assert media.to_pil(media.load(native_vis)[0]).size == pil_img.size

    missing_error = None
    try:
        models.load(MODEL_ID, weights=BASE_ROOT / "runs" / "does_not_exist_dir", device=device)
    except Exception as exc:
        missing_error = f"{type(exc).__name__}: {exc}"
    assert missing_error is not None

    summary = {
        "device": device,
        "reloaded_names": det_dir.names,
        "artifacts_verified": ["run_dir", "export", checkpoints[-1].name],
        "dir_matches_native": True,
        "export_matches_native": True,
        "missing_weights_error": missing_error,
        "klygo_vis": str(klygo_vis),
        "native_vis": str(native_vis),
    }
    files.save(BASE_ROOT / "runs" / "reload_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

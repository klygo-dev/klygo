"""Stage 2: Native Ultralytics and Klygo inference verification for all 17 YOLODetect variants."""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "03-ultralytics-yolo"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "ultralytics/yolo11n",
    "ultralytics/yolo11s",
    "ultralytics/yolo11m",
    "ultralytics/yolo11l",
    "ultralytics/yolo11x",
    "ultralytics/yolov8n",
    "ultralytics/yolov8s",
    "ultralytics/yolov8m",
    "ultralytics/yolov8l",
    "ultralytics/yolov8x",
    "ultralytics/yolo26n",
    "ultralytics/yolo26s",
    "ultralytics/yolo26m",
    "ultralytics/yolo26l",
    "ultralytics/yolo26x",
    "ultralytics/rtdetr-l",
    "ultralytics/rtdetr-x",
)


def _make_sample_image(path):
    files.mkdir(path.parent)
    img = Image.new("RGB", (320, 320), (30, 40, 55))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 50, 150, 170), fill=(220, 50, 50))
    draw.rectangle((170, 140, 280, 260), fill=(50, 200, 70))
    media.save(path, img, overwrite=True, verbose=False)
    return path


def main() -> None:
    files.mkdir(RUN_ROOT)
    sample_a = _make_sample_image(RUN_ROOT / "infer_sample_a.png")
    sample_b = _make_sample_image(RUN_ROOT / "infer_sample_b.png")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    # 1. Native Ultralytics predict vs Klygo raw/hybrid/native/managed/batch/stream/packed
    native_out = detector.model.predict(str(sample_a), device=device, verbose=False)
    raw_out = detector.predict(str(sample_a), mode="raw", verbose=False)
    hybrid_out = detector.predict(str(sample_a), mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert len(raw_out) == len(native_out) == 1
    assert torch.allclose(raw_out[0].boxes.xyxy.cpu(), native_out[0].boxes.xyxy.cpu(), atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1 and len(native_mode_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 2. Native Ultralytics visualization (.plot() -> BGR) and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    native_bgr = native_out[0].plot()
    media.save(native_vis_path, Image.fromarray(native_bgr[:, :, ::-1]), overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # 3. Verify all remaining 16 registered YOLODetect variants (init + managed inference)
    variants_checked = {rep_id: {"status": "PASS", "num_classes": len(detector.names)}}
    for variant_id in ALL_VARIANTS[1:]:
        det_v = models.load(variant_id, device=device)
        out_v = det_v.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
        assert len(out_v) == 1
        variants_checked[variant_id] = {"status": "PASS", "num_classes": len(det_v.names)}
        del det_v
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    result = {
        "model_id": rep_id,
        "device": device,
        "weights_source": "Ultralytics pretrained",
        "variants_passed": len(variants_checked),
        "variants_total": len(ALL_VARIANTS),
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=2", "stream", "packed"],
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

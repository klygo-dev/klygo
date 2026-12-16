"""Stage 2: Native PyTorch and Klygo inference verification for TorchTinyYOLOV2Detect.

Note: torch/tiny-yolov2-voc has no pretrained weight download; weights=None
initializes random parameters to verify the full execution and output contracts.
"""

import json

from PIL import Image, ImageDraw
import torch

from klygo import files, media, models

SLUG = "01-torch-tiny-yolov2"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"


def _make_sample_image(path):
    files.mkdir(path.parent)
    img = Image.new("RGB", (128, 128), (24, 32, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle((18, 22, 62, 66), fill=(220, 40, 40))
    draw.rectangle((70, 56, 112, 108), fill=(40, 210, 60))
    media.save(path, img, verbose=False)
    return path


def main() -> None:
    files.mkdir(RUN_ROOT)
    sample_a = _make_sample_image(RUN_ROOT / "infer_sample_a.png")
    sample_b = _make_sample_image(RUN_ROOT / "infer_sample_b.png")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(42)
    detector = models.load(
        "torch/tiny-yolov2-voc",
        weights=None,
        image_size=64,
        device=device,
    )
    detector.warmup()

    # 1. Native PyTorch direct forward on the same input image
    pil_img = media.to_pil(media.load(sample_a)[0])
    native_tensor = detector.input_hook([pil_img], model=detector.model)
    with torch.no_grad():
        native_out = detector.model(native_tensor)

    # 2. Klygo inference across Raw, Hybrid, Native, Managed, Batch=2, Stream, Packed
    raw_out = detector.predict(pil_img, mode="raw", verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.0, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.0, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.0, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.0, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.0, verbose=False)

    assert tuple(raw_out.shape) == tuple(native_out.shape), f"Raw shape mismatch: {raw_out.shape} vs {native_out.shape}"
    assert torch.allclose(raw_out, native_out, atol=1e-5), "Raw output diverges from native model(inputs)"
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # 3. Native visualization (PIL on decoded boxes) and Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    native_canvas = pil_img.copy()
    draw = ImageDraw.Draw(native_canvas)
    w, h = native_canvas.size
    dense = native_out[0].detach().cpu()
    scores_per_box, class_ids = dense[:, 4:].max(dim=-1)
    top_idx = scores_per_box.argsort(descending=True)[:3]
    for idx in top_idx.tolist():
        x1, y1, x2, y2 = dense[idx, :4].tolist()
        draw.rectangle((x1 * w, y1 * h, x2 * w, y2 * h), outline=(255, 215, 0), width=2)
    media.save(native_vis_path, native_canvas, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (128, 128)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (128, 128)

    result = {
        "model_id": "torch/tiny-yolov2-voc",
        "device": device,
        "weights_source": "random_init (no pretrained weights)",
        "num_classes": len(detector.names),
        "native_shape": list(native_out.shape),
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=2", "stream", "packed"],
        "managed_boxes": len(managed_out[0]),
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

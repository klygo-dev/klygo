"""Stage 2: Native Torchvision and Klygo inference verification for all 3 FasterRCNNDetect variants."""

import json

import numpy as np
from PIL import Image, ImageDraw
import torch
from torchvision.utils import draw_bounding_boxes

from klygo import files, media, models

SLUG = "02-torchvision-faster-rcnn"
RUN_ROOT = files.path("artifacts") / "lifecycle" / SLUG / "runs"
ALL_VARIANTS = (
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
    "torchvision/faster-rcnn-mobilenet-v3-large-fpn",
    "torchvision/faster-rcnn-resnet50-fpn-v2",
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

    # Representative variant with pretrained DEFAULT weights
    rep_id = ALL_VARIANTS[0]
    detector = models.load(rep_id, device=device)
    detector.warmup()

    pil_img = media.to_pil(media.load(sample_a)[0])
    native_tensors = detector.input_hook([pil_img], model=detector.model)
    with torch.no_grad():
        native_out = detector.model(native_tensors)

    raw_out = detector.predict(pil_img, mode="raw", verbose=False)
    hybrid_out = detector.predict(pil_img, mode="hybrid", threshold=0.05, verbose=False)
    native_mode_out = detector.predict(sample_a, mode="native", verbose=False)
    managed_out = detector.predict(sample_a, mode="managed", threshold=0.05, verbose=False)
    batch_out = detector.predict([sample_a, sample_b], mode="managed", batch=2, threshold=0.05, verbose=False)
    stream_out = list(detector.predict([sample_a, sample_b], mode="managed", stream=True, threshold=0.05, verbose=False))
    packed_out = detector.predict([sample_a, sample_b], mode="managed", packed=True, threshold=0.05, verbose=False)

    assert len(raw_out) == len(native_out) == 1
    assert torch.allclose(raw_out[0]["boxes"], native_out[0]["boxes"], atol=1e-4)
    assert torch.allclose(raw_out[0]["scores"], native_out[0]["scores"], atol=1e-4)
    assert len(hybrid_out) == 1 and len(managed_out) == 1
    assert len(batch_out) == 2 and len(stream_out) == 2 and len(packed_out) == 2

    # Native Torchvision visualization via draw_bounding_boxes + Klygo plot/save
    native_vis_path = RUN_ROOT / "infer_native.png"
    img_u8 = torch.from_numpy(np.asarray(pil_img)).permute(2, 0, 1)
    boxes_top = native_out[0]["boxes"][:3].detach().cpu()
    if len(boxes_top) > 0:
        drawn = draw_bounding_boxes(img_u8, boxes_top, width=2)
    else:
        drawn = img_u8
    media.save(native_vis_path, Image.fromarray(drawn.permute(1, 2, 0).numpy()), overwrite=True, verbose=False)

    klygo_vis_path = RUN_ROOT / "infer_klygo.png"
    rendered = managed_out[0].plot(format="pil")
    assert rendered is not None
    managed_out[0].save(klygo_vis_path, overwrite=True)
    assert media.to_pil(media.load(native_vis_path)[0]).size == (320, 320)
    assert media.to_pil(media.load(klygo_vis_path)[0]).size == (320, 320)

    # Verify all remaining variants in FasterRCNNDetect (init + managed inference)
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
        "weights_source": "DEFAULT (COCO pretrained)",
        "variants_checked": variants_checked,
        "raw_matches_native": True,
        "modes_verified": ["raw", "hybrid", "native", "managed", "batch=2", "stream", "packed"],
        "native_vis": str(native_vis_path),
        "klygo_vis": str(klygo_vis_path),
    }
    files.save(RUN_ROOT / "inference_result.json", result, overwrite=True, verbose=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Dynamic registry inventory discovery from klygo/models/models.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_JSON_PATH = REPO_ROOT / "klygo" / "models" / "models.json"

CLASS_TO_PROFILE: Dict[str, str] = {
    "YOLODetect": "ultralytics",
    "YOLOWorldDetect": "ultralytics",
    "TorchTinyYOLOV2Detect": "torch",
    "FasterRCNNDetect": "torchvision",
    "KerasTinyYOLOV2Detect": "keras",
    "KerasCVYOLOV8Detect": "keras-cv",
    "KerasHubRetinaNetDetect": "keras-hub",
    "DFineDetect": "keras-hub",
    "TensorFlowSSDMobileNetV2Detect": "tensorflow",
    "PaddlePPYOLOEDetect": "paddle",
    "Detectron2FasterRCNNDetect": "detectron2",
    "MMDetRTMDetDetect": "mmdet",
    "SuperGradientsYOLONASDetect": "super-gradients",
    "RFDETRDetect": "rfdetr",
    "DETRDetect": "transformers",
    "GroundingDinoDetect": "transformers",
    "Florence2Detect": "florence2",
    "LocateAnythingDetect": "locate-anything",
}

KERAS_CLASSES = frozenset({
    "KerasTinyYOLOV2Detect",
    "KerasCVYOLOV8Detect",
    "KerasHubRetinaNetDetect",
    "DFineDetect",
})

DEVICE_MAP_CLASSES = frozenset({
    "DETRDetect",
    "GroundingDinoDetect",
    "Florence2Detect",
    "LocateAnythingDetect",
})

DEFAULT_PROMPTS: Dict[str, Any] = {
    "GroundingDinoDetect": ["person", "car"],
    "Florence2Detect": "<OD>",
    "LocateAnythingDetect": ["person"],
    "YOLOWorldDetect": ["person", "car"],
}

# One representative model per detector class across all 18 classes
REPRESENTATIVE_18_MODELS: List[str] = [
    "ultralytics/yolov8n",
    "ultralytics/yolov8s-worldv2",
    "torch/tiny-yolov2-voc",
    "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
    "keras/tiny-yolov2-voc",
    "keras-cv/yolo-v8-m-pascalvoc",
    "keras-hub/retinanet-resnet50-fpn-coco",
    "keras-hub/dfine-nano-coco",
    "tensorflow/ssd-mobilenet-v2-320-coco",
    "paddledetection/ppyoloe-plus-s-coco",
    "detectron2/faster-rcnn-r50-fpn",
    "mmdet/rtmdet-tiny",
    "super-gradients/yolo-nas-s",
    "rfdetr/nano",
    "huggingface/detr-resnet-50",
    "huggingface/grounding-dino-tiny",
    "huggingface/florence-2-base",
    "huggingface/locate-anything-3b",
]

# Disconnect-safe waves covering all 18 detector classes
AUDIT_WAVES: Dict[int, List[str]] = {
    1: [
        "ultralytics/yolov8n",
        "ultralytics/yolov8s-worldv2",
        "torch/tiny-yolov2-voc",
        "torchvision/faster-rcnn-mobilenet-v3-large-320-fpn",
    ],
    2: [
        "keras/tiny-yolov2-voc",
        "keras-cv/yolo-v8-m-pascalvoc",
        "keras-hub/retinanet-resnet50-fpn-coco",
        "keras-hub/dfine-nano-coco",
    ],
    3: [
        "tensorflow/ssd-mobilenet-v2-320-coco",
        "rfdetr/nano",
        "detectron2/faster-rcnn-r50-fpn",
        "mmdet/rtmdet-tiny",
    ],
    4: [
        "paddledetection/ppyoloe-plus-s-coco",
        "super-gradients/yolo-nas-s",
        "huggingface/detr-resnet-50",
        "huggingface/grounding-dino-tiny",
    ],
    5: [
        "huggingface/florence-2-base",
        "huggingface/locate-anything-3b",
    ],
}


def _short_class_name(class_path: str) -> str:
    return str(class_path or "").rsplit(".", 1)[-1]


def discover_registry_inventory(
    models_json_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Read models.json dynamically and return every concrete registered model entry."""
    path = models_json_path or MODELS_JSON_PATH
    raw = json.loads(path.read_text(encoding="utf-8"))
    inventory: List[Dict[str, Any]] = []

    for pattern, base_entry in raw.items():
        if not isinstance(base_entry, dict):
            continue
        options = base_entry.get("option")
        if isinstance(options, dict) and options:
            for model_id, override in options.items():
                merged = dict(base_entry)
                merged.pop("option", None)
                if isinstance(override, dict):
                    merged_details = dict(base_entry.get("details", {}))
                    merged_details.update(dict(override.get("details", {})))
                    merged.update(override)
                    merged["details"] = merged_details
                    merged_model = dict(base_entry.get("model", {}))
                    merged_model.update(dict(override.get("model", {})))
                    merged["model"] = merged_model
                inventory.append(_build_entry(model_id, pattern, merged))
        else:
            inventory.append(_build_entry(pattern, pattern, base_entry))

    inventory.sort(key=lambda item: (item["detector_class"], item["model_id"]))
    return inventory


def _build_entry(model_id: str, pattern: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    class_path = str(entry.get("class") or "")
    short_cls = _short_class_name(class_path)
    details = dict(entry.get("details") or {})
    model_cfg = dict(entry.get("model") or {})
    profile = entry.get("environment_profile") or CLASS_TO_PROFILE.get(short_cls, "unknown")

    return {
        "model_id": model_id,
        "registry_pattern": pattern,
        "detector_class": short_cls,
        "class_path": class_path,
        "backend": details.get("backend") or "unknown",
        "library": details.get("library") or "unknown",
        "environment_profile": profile,
        "num_params": details.get("num_params"),
        "default_device": model_cfg.get("device"),
        "default_dtype": model_cfg.get("dtype"),
        "default_device_map": model_cfg.get("device_map"),
        "is_keras": short_cls in KERAS_CLASSES,
        "supports_device_map": short_cls in DEVICE_MAP_CLASSES,
        "default_prompt": DEFAULT_PROMPTS.get(short_cls),
        "requires_remote_code": short_cls == "LocateAnythingDetect",
        "random_init_fallback": short_cls == "SuperGradientsYOLONASDetect",
    }

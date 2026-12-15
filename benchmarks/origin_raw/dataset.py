"""COCO15 manifest creation, caching, and SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image


COCO_VAL_BASE_URL = "http://images.cocodataset.org/val2017"
DEFAULT_MANIFEST = Path(__file__).resolve().parent / "datasets" / "coco15" / "manifest.json"
GROUPS: Tuple[str, ...] = (
    "few_objects",
    "medium_objects",
    "many_objects",
    "many_small_objects",
    "large_objects",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_coco15_manifest(
    annotations_json: Path,
    output_manifest: Path = DEFAULT_MANIFEST,
    cache_dir: Path = Path("artifacts/coco15/images"),
    *,
    seed: int = 42,
) -> Path:
    """Deterministically pick 15 unique COCO val2017 images across 5 groups and freeze hashes."""
    data = json.loads(Path(annotations_json).read_text(encoding="utf-8"))
    images_by_id = {int(img["id"]): img for img in data["images"]}
    anns_by_img: Dict[int, List[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        if not ann.get("iscrowd", 0):
            anns_by_img[int(ann["image_id"])].append(ann)

    buckets: Dict[str, List[dict]] = {g: [] for g in GROUPS}
    for img_id, img in images_by_id.items():
        anns = anns_by_img.get(img_id, [])
        if not anns:
            continue
        w, h = int(img["width"]), int(img["height"])
        area_img = float(w * h)
        count = len(anns)
        small_count = sum(1 for a in anns if float(a.get("area", 0.0)) < 1024.0)
        has_large = any(
            float(a.get("area", 0.0)) > 9216.0 and float(a.get("area", 0.0)) / area_img >= 0.35
            for a in anns
        )

        if 1 <= count <= 2:
            buckets["few_objects"].append(img)
        if 3 <= count <= 6:
            buckets["medium_objects"].append(img)
        if count >= 10:
            buckets["many_objects"].append(img)
        if small_count >= 4:
            buckets["many_small_objects"].append(img)
        if has_large:
            buckets["large_objects"].append(img)

    rng = np.random.default_rng(seed)
    chosen_ids: set[int] = set()
    entries: List[Dict[str, Any]] = []
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Pick hardest/rarest groups first to avoid exhausting overlaps
    selection_order = (
        "many_small_objects",
        "large_objects",
        "many_objects",
        "few_objects",
        "medium_objects",
    )
    for group in selection_order:
        candidates = sorted(buckets[group], key=lambda item: int(item["id"]))
        order = rng.permutation(len(candidates))
        picked = 0
        for idx in order:
            img = candidates[int(idx)]
            img_id = int(img["id"])
            if img_id in chosen_ids:
                continue
            filename = str(img["file_name"])
            url = str(img.get("coco_url") or f"{COCO_VAL_BASE_URL}/{filename}")
            local_path = cache_dir / filename
            if not local_path.is_file():
                urllib.request.urlretrieve(url, local_path)
            with Image.open(local_path) as im:
                im.verify()
            chosen_ids.add(img_id)
            entries.append({
                "source": "COCO",
                "split": "val2017",
                "seed": seed,
                "image_id": img_id,
                "filename": filename,
                "url": url,
                "width": int(img["width"]),
                "height": int(img["height"]),
                "group": group,
                "object_count": len(anns_by_img[img_id]),
                "license": img.get("license"),
                "sha256": sha256_file(local_path),
            })
            picked += 1
            if picked == 3:
                break
        if picked < 3:
            raise RuntimeError(f"Could only select {picked} images for group {group}")

    # Deterministic canonical order by group then image_id
    entries.sort(key=lambda e: (GROUPS.index(e["group"]), e["image_id"]))
    manifest = {
        "name": "Klygo COCO15",
        "source": "COCO val2017",
        "seed": seed,
        "groups": {g: 3 for g in GROUPS},
        "images": entries,
    }
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output_manifest


def load_coco15(
    manifest_path: Path = DEFAULT_MANIFEST,
    cache_dir: Path = Path("artifacts/coco15/images"),
) -> Tuple[List[Dict[str, Any]], List[Image.Image], str]:
    """Load and SHA-256 verify all 15 frozen COCO15 images from manifest."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"COCO15 manifest not found at {manifest_path}. Run --build-manifest first."
        )
    manifest_hash = sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = list(manifest["images"])
    if len(entries) != 15:
        raise ValueError(f"Expected 15 images in COCO15 manifest, found {len(entries)}")

    cache_dir.mkdir(parents=True, exist_ok=True)
    pil_images: List[Image.Image] = []
    for entry in entries:
        local_path = cache_dir / entry["filename"]
        if not local_path.is_file():
            urllib.request.urlretrieve(entry["url"], local_path)
        actual_hash = sha256_file(local_path)
        if actual_hash != entry["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {entry['filename']}: expected {entry['sha256']}, got {actual_hash}"
            )
        with Image.open(local_path) as im:
            rgb = im.convert("RGB")
            rgb.load()
        pil_images.append(rgb)

    return entries, pil_images, manifest_hash

"""Stage 3: Native Ultralytics YOLO training interrupted after epoch 1 for full-state resume."""

import hashlib
import json

import torch
from ultralytics import YOLO

from examples.training.make_smoke_dataset import make_dataset
from klygo import files

SLUG = "03-ultralytics-yolo"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
PROJECT_DIR = BASE_ROOT / "runs"
RUN_NAME = "train_run"
TRAIN_OUTPUT = PROJECT_DIR / RUN_NAME


class _StopAfterEpoch1(Exception):
    """Intentional interruption right after epoch 1 saves full optimizer state."""


def dataset_fingerprint(root) -> str:
    digest = hashlib.sha256()
    for path in sorted(files.find(root, "*", recursive=True)):
        if files.is_file(path):
            rel = str(path.relative_to(root)).replace("\\", "/")
            digest.update(rel.encode("utf-8"))
            digest.update(files.hash(path, algorithm="sha256").encode("utf-8"))
    return digest.hexdigest()


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    data_yaml = YOLO_DATASET / "data.yaml"
    data_cfg = files.load(data_yaml, verbose=False)
    data_cfg["path"] = str(YOLO_DATASET.resolve())
    files.save(data_yaml, data_cfg, overwrite=True, verbose=False)
    fp = dataset_fingerprint(YOLO_DATASET)
    device = 0 if torch.cuda.is_available() else "cpu"

    native = YOLO("yolo11n.pt")

    def _interrupt_after_first_epoch(trainer) -> None:
        if trainer.epoch == 0:
            raise _StopAfterEpoch1()

    native.add_callback("on_fit_epoch_end", _interrupt_after_first_epoch)
    try:
        native.train(
            data=str((YOLO_DATASET / "data.yaml").resolve()),
            epochs=2,
            batch=2,
            imgsz=64,
            device=device,
            seed=42,
            workers=0,
            plots=False,
            project=str(PROJECT_DIR.resolve()),
            name=RUN_NAME,
            exist_ok=True,
            verbose=False,
        )
    except _StopAfterEpoch1:
        pass

    last_pt = TRAIN_OUTPUT / "weights" / "last.pt"
    assert files.is_file(last_pt), f"Expected interrupted checkpoint at {last_pt}"
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    assert ckpt.get("optimizer") is not None, "Expected non-empty optimizer state in interrupted last.pt"
    assert ckpt.get("epoch") == 0, f"Expected epoch=0 in interrupted checkpoint, got {ckpt.get('epoch')}"
    assert files.is_file(TRAIN_OUTPUT / "results.csv")

    summary = {
        "dataset_sha256": fp,
        "device": f"cuda:{device}" if isinstance(device, int) else device,
        "interrupted_after_epoch": 1,
        "checkpoint_epoch_index": ckpt.get("epoch"),
        "has_optimizer_state": ckpt.get("optimizer") is not None,
        "artifacts": sorted(p.name for p in files.list_entries(TRAIN_OUTPUT)),
    }
    files.save(PROJECT_DIR / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Stage 3: Native RF-DETR Nano training (epoch 1) on synthetic YOLO dataset."""

import json

from rfdetr import RFDETRNano
import torch

from examples.training.make_smoke_dataset import make_dataset
from klygo import files

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    data_yaml = YOLO_DATASET / "data.yaml"
    settings = files.load(data_yaml, verbose=False)
    settings["path"] = str(YOLO_DATASET.resolve())
    files.save(data_yaml, settings, overwrite=True, verbose=False)

    raw_names = settings["names"]
    names = dict(raw_names) if isinstance(raw_names, dict) else dict(enumerate(raw_names))
    names = {int(cid): label for cid, label in names.items()}

    files.mkdir(TRAIN_OUTPUT)
    architecture = {"num_classes": len(names), "resolution": 384}
    files.save(
        TRAIN_OUTPUT / "klygo-checkpoint.json",
        {"names": names, "model_config": architecture},
        overwrite=True,
        verbose=False,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = RFDETRNano(**architecture, device=device)
    model.train(
        dataset_file="yolo",
        dataset_dir=str(YOLO_DATASET.resolve()),
        output_dir=str(TRAIN_OUTPUT.resolve()),
        epochs=1,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
        checkpoint_interval=1,
    )

    entries = sorted(p.name for p in files.list_entries(TRAIN_OUTPUT))
    has_ckpt = any(name in entries for name in ("last.ckpt", "checkpoint.pth", "checkpoint_best_total.pth", "checkpoint_best_regular.pth"))
    assert has_ckpt, f"Expected RF-DETR checkpoint in {TRAIN_OUTPUT}, found {entries}"

    summary = {
        "device": device,
        "architecture": architecture,
        "entries": entries,
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

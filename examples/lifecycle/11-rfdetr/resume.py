"""Stage 4: Fresh-process RF-DETR Nano resume (epoch 1 -> 2)."""

import json

from rfdetr import RFDETRNano
import torch

from klygo import files

SLUG = "11-rfdetr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"


def main() -> None:
    meta = files.load(TRAIN_OUTPUT / "klygo-checkpoint.json", verbose=False)
    architecture = meta["model_config"]

    resume_candidates = [
        TRAIN_OUTPUT / "last.ckpt",
        TRAIN_OUTPUT / "checkpoint.pth",
        *sorted(files.find(TRAIN_OUTPUT, "*.ckpt", recursive=True)),
        TRAIN_OUTPUT / "checkpoint_best_total.pth",
        TRAIN_OUTPUT / "checkpoint_best_regular.pth",
        TRAIN_OUTPUT / "checkpoint_best_ema.pth",
        *sorted(files.find(TRAIN_OUTPUT, "*.pth", recursive=True)),
    ]
    resume_path = next((p for p in resume_candidates if files.is_file(p)), None)
    assert resume_path is not None, f"Missing resume checkpoint in {TRAIN_OUTPUT}: {sorted(p.name for p in files.list_entries(TRAIN_OUTPUT))}"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = RFDETRNano(**architecture, device=device)
    model.train(
        dataset_file="yolo",
        dataset_dir=str(YOLO_DATASET.resolve()),
        output_dir=str(TRAIN_OUTPUT.resolve()),
        epochs=2,
        batch_size=2,
        grad_accum_steps=1,
        num_workers=0,
        tensorboard=False,
        checkpoint_interval=1,
        resume=str(resume_path.resolve()),
    )

    entries = sorted(p.name for p in files.list_entries(TRAIN_OUTPUT))
    summary = {
        "device": device,
        "resumed_from": resume_path.name,
        "entries": entries,
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

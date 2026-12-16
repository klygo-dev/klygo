"""Stage 3: Native PaddleDetection Trainer training (epoch 1) with VisualDL logging."""

import json

import paddle
from ppdet.core.workspace import load_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config, check_gpu, check_version
import ppdet.utils.download as ppdet_download

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
COCO_DATASET = BASE_ROOT / "dataset_coco"
RUN_PARENT = BASE_ROOT / "runs"
TRAIN_OUTPUT = RUN_PARENT / "custom_ppyoloe"


def main() -> None:
    files.remove(YOLO_DATASET, missing_ok=True)
    files.remove(COCO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    datasets.convert(
        source=YOLO_DATASET,
        target=COCO_DATASET,
        src_format="yolo",
        dst_format="coco",
        mode="preserve",
    )

    annotations = files.load(COCO_DATASET / "annotations/instances_train.json", verbose=False)
    categories = annotations["categories"]
    names = {index: category["name"] for index, category in enumerate(categories)}

    files.mkdir(TRAIN_OUTPUT)
    files.copy(files.path(ppdet_download.CONFIGS_HOME), TRAIN_OUTPUT / "configs")
    custom_cfg = TRAIN_OUTPUT / "configs" / "klygo" / "custom_ppyoloe.yml"
    files.mkdir(custom_cfg.parent)

    use_gpu = paddle.is_compiled_with_cuda()
    device = "gpu:0" if use_gpu else "cpu"
    paddle.set_device(device)

    config = {
        "_BASE_": ["../ppyoloe/ppyoloe_plus_crn_s_80e_coco.yml"],
        "num_classes": len(names),
        "epoch": 1,
        "snapshot_epoch": 1,
        "save_dir": str(TRAIN_OUTPUT.resolve()),
        "use_gpu": use_gpu,
        "worker_num": 0,
        "log_iter": 1,
        "TrainReader": {"batch_size": 2, "worker_num": 0},
        "EvalReader": {"batch_size": 1, "worker_num": 0},
        "TrainDataset": {
            "name": "COCODataSet",
            "dataset_dir": str(COCO_DATASET.resolve()),
            "image_dir": "images",
            "anno_path": "annotations/instances_train.json",
            "data_fields": ["image", "gt_bbox", "gt_class", "is_crowd"],
            "allow_empty": True,
        },
        "EvalDataset": {
            "name": "COCODataSet",
            "dataset_dir": str(COCO_DATASET.resolve()),
            "image_dir": "images",
            "anno_path": "annotations/instances_val.json",
            "allow_empty": True,
        },
        "TestDataset": {
            "name": "ImageFolder",
            "dataset_dir": str(COCO_DATASET.resolve()),
            "anno_path": "annotations/instances_val.json",
        },
    }
    files.save(custom_cfg, config, overwrite=True, verbose=False)
    files.save(
        TRAIN_OUTPUT / "klygo-checkpoint.json",
        {"names": names, "model_config": "configs/klygo/custom_ppyoloe.yml"},
        overwrite=True,
        verbose=False,
    )

    cfg = load_config(str(custom_cfg))
    cfg.use_gpu = use_gpu
    cfg.use_vdl = True
    cfg.vdl_log_dir = str((TRAIN_OUTPUT / "vdl").resolve())
    check_config(cfg)
    check_gpu(cfg.use_gpu)
    check_version()

    trainer = Trainer(cfg, mode="train")
    if cfg.get("pretrain_weights"):
        trainer.load_weights(cfg.pretrain_weights)
    trainer.train(validate=True)

    pdparams = sorted(p.name for p in files.find(TRAIN_OUTPUT, "*.pdparams"))
    vdl_files = sorted(files.find(TRAIN_OUTPUT / "vdl", "vdlrecords*", recursive=True))
    assert pdparams, f"Expected .pdparams checkpoint in {TRAIN_OUTPUT}"
    assert vdl_files, f"Expected VisualDL log in {TRAIN_OUTPUT / 'vdl'}"

    summary = {
        "device": device,
        "names": names,
        "epoch": 1,
        "pdparams": pdparams,
        "vdl_count": len(vdl_files),
    }
    files.save(RUN_PARENT / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

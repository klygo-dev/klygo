"""Stage 4: Fresh-process PaddleDetection Trainer resume (epoch 1 -> 2)."""

import json

import paddle
from ppdet.core.workspace import load_config
from ppdet.engine import Trainer
from ppdet.utils.check import check_config, check_gpu, check_version

from klygo import files

SLUG = "14-paddle-ppyoloe"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
RUN_PARENT = BASE_ROOT / "runs"
TRAIN_OUTPUT = RUN_PARENT / "custom_ppyoloe"


def main() -> None:
    custom_cfg = TRAIN_OUTPUT / "configs" / "klygo" / "custom_ppyoloe.yml"
    assert files.is_file(custom_cfg)

    raw_cfg = files.load(custom_cfg, verbose=False)
    raw_cfg["epoch"] = 2
    files.save(custom_cfg, raw_cfg, overwrite=True, verbose=False)

    resume_candidates = (TRAIN_OUTPUT / "0.pdparams", TRAIN_OUTPUT / "model_final.pdparams")
    resume_file = next((p for p in resume_candidates if files.is_file(p)), None)
    assert resume_file is not None, f"Missing resume checkpoint in {TRAIN_OUTPUT}"
    resume_prefix = str(resume_file.with_suffix("").resolve())

    use_gpu = paddle.is_compiled_with_cuda()
    device = "gpu:0" if use_gpu else "cpu"
    paddle.set_device(device)

    cfg = load_config(str(custom_cfg))
    cfg.use_gpu = use_gpu
    cfg.use_vdl = True
    cfg.vdl_log_dir = str((TRAIN_OUTPUT / "vdl").resolve())
    check_config(cfg)
    check_gpu(cfg.use_gpu)
    check_version()

    trainer = Trainer(cfg, mode="train")
    trainer.resume_weights(resume_prefix)
    trainer.train(validate=True)

    pdparams = sorted(p.name for p in files.find(TRAIN_OUTPUT, "*.pdparams"))
    summary = {
        "device": device,
        "resumed_from": resume_file.name,
        "epoch_after_resume": 2,
        "pdparams": pdparams,
    }
    files.save(RUN_PARENT / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

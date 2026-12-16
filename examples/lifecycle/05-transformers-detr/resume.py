"""Stage 4: Fresh-process Hugging Face Trainer resume (epoch 1 -> 2) and export for DETRDetect."""

import json

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torchvision.datasets import CocoDetection
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from klygo import files

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
PRETRAINED = "facebook/detr-resnet-50"


def main() -> None:
    checkpoints = sorted(p for p in files.list_entries(TRAIN_OUTPUT) if p.name.startswith("checkpoint-"))
    assert checkpoints, f"Expected checkpoint-* directory from train.py in {TRAIN_OUTPUT}"
    resume_dir = checkpoints[-1]
    state_before = files.load(TRAIN_OUTPUT / "trainer_state.json", verbose=False)
    step_before = state_before["global_step"]

    train_dataset = CocoDetection(
        str(COCO_DATASET / "images"), str(COCO_DATASET / "annotations/instances_train.json")
    )
    val_dataset = CocoDetection(
        str(COCO_DATASET / "images"), str(COCO_DATASET / "annotations/instances_val.json")
    )
    category_ids = sorted(train_dataset.coco.cats)
    category_to_label = {cid: index for index, cid in enumerate(category_ids)}
    names = {index: train_dataset.coco.cats[cid]["name"] for index, cid in enumerate(category_ids)}

    processor = AutoImageProcessor.from_pretrained(PRETRAINED)
    model = AutoModelForObjectDetection.from_pretrained(
        PRETRAINED,
        id2label=names,
        label2id={name: cid for cid, name in names.items()},
        ignore_mismatched_sizes=True,
    )

    def collate(items):
        images, targets = [], []
        for index, (image, annotations) in enumerate(items):
            images.append(image)
            targets.append(
                {
                    "image_id": annotations[0]["image_id"] if annotations else index,
                    "annotations": [
                        {**row, "category_id": category_to_label[row["category_id"]]}
                        for row in annotations
                    ],
                }
            )
        return processor(images=images, annotations=targets, return_tensors="pt")

    class ValidationAP(TrainerCallback):
        def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
            records = []
            was_training = model.training
            model.eval()
            try:
                with torch.inference_mode():
                    for index, (image, _) in enumerate(val_dataset):
                        inputs = processor(images=image, return_tensors="pt").to(model.device)
                        result = processor.post_process_object_detection(
                            model(**inputs),
                            threshold=0.001,
                            target_sizes=[image.size[::-1]],
                        )[0]
                        for i in result["scores"].argsort(descending=True)[:100]:
                            x1, y1, x2, y2 = result["boxes"][i].tolist()
                            records.append(
                                {
                                    "image_id": val_dataset.ids[index],
                                    "category_id": category_ids[int(result["labels"][i])],
                                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                                    "score": float(result["scores"][i]),
                                }
                            )
            finally:
                model.train(was_training)
            if records:
                predictions = val_dataset.coco.loadRes(records)
            else:
                predictions = COCO()
                predictions.dataset = {**val_dataset.coco.dataset, "annotations": []}
                predictions.createIndex()
            evaluator = COCOeval(val_dataset.coco, predictions, "bbox")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
            recorded = {
                "eval_map": float(evaluator.stats[0]),
                "eval_map_50": float(evaluator.stats[1]),
            }
            metrics.update(recorded)
            self.trainer.log(recorded)
            return control

    use_cuda = torch.cuda.is_available()
    arguments = TrainingArguments(
        output_dir=str(TRAIN_OUTPUT),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        logging_steps=1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_map",
        greater_is_better=True,
        remove_unused_columns=False,
        label_names=["labels"],
        report_to=[],
        seed=42,
        data_seed=42,
        fp16=False,
        use_cpu=not use_cuda,
        dataloader_num_workers=0,
        save_total_limit=2,
    )
    callback = ValidationAP()
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate,
        processing_class=processor,
        callbacks=[callback],
    )
    callback.trainer = trainer
    trainer.train(resume_from_checkpoint=str(resume_dir))
    trainer.save_state()

    export_dir = TRAIN_OUTPUT / "export"
    trainer.save_model(str(export_dir))
    processor.save_pretrained(str(export_dir))

    state_after = files.load(TRAIN_OUTPUT / "trainer_state.json", verbose=False)
    step_after = state_after["global_step"]
    assert step_after > step_before, f"Expected global_step to advance: {step_before} -> {step_after}"
    assert files.is_file(export_dir / "config.json")
    assert files.is_file(export_dir / "preprocessor_config.json")

    summary = {
        "device": "cuda:0" if use_cuda else "cpu",
        "resumed_from": resume_dir.name,
        "step_before_resume": step_before,
        "step_after_resume": step_after,
        "log_history_entries": len(state_after.get("log_history", [])),
        "export_files": sorted(p.name for p in files.list_entries(export_dir)),
    }
    files.save(BASE_ROOT / "runs" / "resume_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

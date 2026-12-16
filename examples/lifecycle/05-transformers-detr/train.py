"""Stage 3: Native Hugging Face Trainer DETR training (epoch 1) with COCOeval and export."""

import hashlib
import json

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import torch
from torchvision.datasets import CocoDetection
import transformers
from transformers import (
    AutoImageProcessor,
    AutoModelForObjectDetection,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from examples.training.make_smoke_dataset import make_dataset
from klygo import datasets, files

SLUG = "05-transformers-detr"
BASE_ROOT = files.path("artifacts") / "lifecycle" / SLUG
YOLO_DATASET = BASE_ROOT / "dataset_yolo"
COCO_DATASET = BASE_ROOT / "dataset_coco"
TRAIN_OUTPUT = BASE_ROOT / "runs" / "train_run"
PRETRAINED = "facebook/detr-resnet-50"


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
    files.remove(COCO_DATASET, missing_ok=True)
    files.remove(TRAIN_OUTPUT, missing_ok=True)

    make_dataset(YOLO_DATASET)
    fp = dataset_fingerprint(YOLO_DATASET)
    datasets.convert(
        source=YOLO_DATASET,
        target=COCO_DATASET,
        src_format="yolo",
        dst_format="coco",
        mode="preserve",
    )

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
    before = [p.detach().cpu().clone() for p in model.parameters() if p.requires_grad]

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

    files.mkdir(TRAIN_OUTPUT)
    files.save(
        TRAIN_OUTPUT / "training_manifest.json",
        {"dataset_sha256": fp, "pretrained": PRETRAINED, "transformers": transformers.__version__},
        overwrite=True,
        verbose=False,
    )

    use_cuda = torch.cuda.is_available()
    arguments = TrainingArguments(
        output_dir=str(TRAIN_OUTPUT),
        num_train_epochs=1,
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
    trainer.train()
    trainer.save_state()

    after = [p.detach().cpu() for p in model.parameters() if p.requires_grad]
    weight_delta = sum(float((a - b).abs().sum()) for a, b in zip(after, before))
    assert weight_delta > 0.0, "Model parameters did not update during training"

    checkpoints = sorted(p for p in files.list_entries(TRAIN_OUTPUT) if p.name.startswith("checkpoint-"))
    assert checkpoints, "Expected at least one checkpoint-* directory"
    assert files.is_file(TRAIN_OUTPUT / "trainer_state.json")

    summary = {
        "dataset_sha256": fp,
        "transformers": transformers.__version__,
        "device": "cuda:0" if use_cuda else "cpu",
        "weight_delta": round(weight_delta, 6),
        "checkpoints": [p.name for p in checkpoints],
        "global_step": trainer.state.global_step,
    }
    files.save(BASE_ROOT / "runs" / "train_result.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

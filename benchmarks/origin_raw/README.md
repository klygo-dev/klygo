# Klygo Origin vs Native Benchmark (`benchmarks/origin_raw/`)

Independent diagnostic benchmark implementing **Origin-Native Standard v2** (see [STANDARD.md](STANDARD.md)).

The module path and raw timing keys remain compatible with existing analysis scripts.
Use a fresh output directory for v2. The public call is `predict([image], native=True)`.
Add `--confirmation-repeats 5` for a second phase with reversed order or
`--profile` for separate profiling. Both are off by default.

## Quickstart

### 1. Build or verify frozen COCO15 manifest
```bash
python -m benchmarks.origin_raw.run --build-manifest \
  --annotations-json /path/to/instances_val2017.json \
  --manifest benchmarks/origin_raw/datasets/coco15/manifest.json
```

### 2. Run a single model smoke test (GPU FP16)
```bash
python -m benchmarks.origin_raw.run \
  --models ultralytics/yolov8n \
  --device cuda:0 --dtype float16 \
  --output-dir benchmarks/results/origin_raw
```

### 3. Run in disconnect-safe waves across isolated Klygo envs
```bash
python -m benchmarks.origin_raw.run --wave 1 --use-klygo-envs --resume --output-dir /content/origin_native_v2_results
python -m benchmarks.origin_raw.run --wave 2 --use-klygo-envs --resume --output-dir /content/origin_native_v2_results
python -m benchmarks.origin_raw.run --wave 3 --use-klygo-envs --resume --output-dir /content/origin_native_v2_results
python -m benchmarks.origin_raw.run --wave 4 --use-klygo-envs --resume --output-dir /content/origin_native_v2_results
```

Waves:
- **Wave 1**: `ultralytics/yolov8n`, `torchvision/faster-rcnn-mobilenet-v3-large-320-fpn`, `huggingface/detr-resnet-50`
- **Wave 2**: `torch/tiny-yolov2-voc`, `keras/tiny-yolov2-voc`, `keras-hub/dfine-nano-coco`, `keras-cv/yolo-v8-m-pascalvoc`
- **Wave 3**: `tensorflow/ssd-mobilenet-v2-320-coco`, `rfdetr/nano`, `detectron2/faster-rcnn-r50-fpn`
- **Wave 4**: `mmdet/rtmdet-tiny`, `paddledetection/ppyoloe-plus-s-coco`, `super-gradients/yolo-nas-s`

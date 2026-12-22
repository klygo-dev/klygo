"""Run one detector per fresh process. Record failures alongside measured samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

MODELS = (
    "detectron2/faster-rcnn-r50-fpn", "huggingface/detr-resnet-50",
    "huggingface/florence-2-base", "huggingface/grounding-dino-tiny",
    "huggingface/locate-anything-3b", "keras-cv/yolo-v8-m-pascalvoc",
    "keras-hub/dfine-nano-coco", "keras-hub/retinanet-resnet50-fpn-coco",
    "keras/tiny-yolov2-voc", "mmdet/rtmdet-tiny", "paddledetection/ppyoloe-plus-s-coco",
    "rfdetr/nano", "super-gradients/yolo-nas-s", "tensorflow/ssd-mobilenet-v2-320-coco",
    "torch/tiny-yolov2-voc", "torchvision/faster-rcnn-mobilenet-v3-large-fpn",
    "ultralytics/yolov8n", "ultralytics/yolov8s-worldv2", "ultralytics/yolo11n",
)


def save(folder, record):
    with tempfile.NamedTemporaryFile("w", dir=folder, delete=False) as tmp:
        json.dump(record, tmp, allow_nan=False, sort_keys=True)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, folder / (str(record["case"]) + ".json"))


def run(args, record):
    import cv2
    import numpy as np
    import torch
    from klygo import models

    torch.manual_seed(42)
    np.random.seed(42)
    gpu = torch.cuda.get_device_name()
    if "L4" not in gpu.split():
        raise RuntimeError(gpu)
    record.update(gpu=gpu, torch=torch.__version__, cuda=torch.version.cuda)
    name = record["model"]
    prompt = ["person", "bus", "car"] if args.case in (4, 5, 18) else None
    kwargs = {"device": "cuda:0"}
    if args.case in (2, 4, 17, 18, 19):
        kwargs["dtype"] = "float16"
    if args.case == 5 and args.allow_nvidia_code:
        kwargs["model_trust_remote_code"] = True
    record.update(options=kwargs, prompt=prompt)
    record["stage"] = "load"
    save(args.output, record)
    model = models.load(name, **kwargs)
    record["wrapper"] = type(model).__name__
    backend = model.model
    param = None
    # RF-DETR may expose the actual module through two nested facades.
    for _ in range(3):
        parameters = getattr(backend, "parameters", None)
        if callable(parameters):
            param = next(iter(parameters()), None)
            if param is not None:
                break
        backend = getattr(backend, "model", None)
        if backend is None:
            break
    if param is not None:
        record.update(actual_device=str(getattr(param, "device", None) or param.place),
                      actual_dtype=str(param.dtype))
        on_gpu = getattr(param, "is_cuda", None)
        if on_gpu is None:
            on_gpu = param.place.is_gpu_place()
        if not on_gpu:
            raise RuntimeError("model parameters on CPU")
    elif hasattr(model.model, "variables"):
        variable = next(iter(model.model.variables), None)
        if variable is not None:
            value = getattr(variable, "value", variable)
            device = getattr(value, "device", None) or getattr(variable, "device", None)
            if device:
                record.update(actual_device=str(device), actual_dtype=str(variable.dtype))
                if "cpu" in str(device).lower():
                    raise RuntimeError("first model variable on CPU")
    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError("unreadable input")
    images = [cv2.resize(image, (640, 384)), cv2.flip(cv2.resize(image, (640, 384)), 1)]
    source = images * (args.frames // 2)
    calls = []
    forward = model.forward

    def counted(images, **kw):
        calls.append(len(images))
        return forward(images=images, **kw)

    model.forward = counted

    def consume(mode, batch, check=False):
        calls.clear()
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = model.predict(source, native=mode == "native", stream=mode != "packed",
                                packed=mode == "packed", batch=batch, workers=2, prefetch=1,
                                prompt=prompt, verbose=False)
        rows = []
        count = 0
        try:
            for output in outputs:
                if mode != "native":
                    if check:
                        rows.append(output.boxes.copy())
                        np.testing.assert_array_equal(output.image, source[count])
                    elif mode == "full":
                        _ = output.boxes, output.image
                count += 1
        finally:
            if hasattr(outputs, "close"):
                outputs.close()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        expected = [min(batch, len(source) - i) for i in range(0, len(source), batch)]
        if calls != expected or count != len(source):
            raise RuntimeError((calls, expected, count))
        return rows, dict(mode=mode, batch=batch, frames=count, forward=len(calls),
                          seconds=seconds, fps=count / seconds)

    for batch in args.batches:
        record["stage"] = f"native B{batch}"
        save(args.output, record)
        consume("native", batch)
        record["stage"] = f"managed B{batch}"
        save(args.output, record)
        baseline, _ = consume("managed", batch, True)
        record["stage"] = f"packed B{batch}"
        save(args.output, record)
        packed, _ = consume("packed", batch, True)
        for x, y in zip(baseline, packed, strict=True):
            np.testing.assert_allclose(x, y, atol=1e-4, rtol=0)
        record.setdefault("packed_parity", []).append(batch)
        record["stage"] = f"timed B{batch}"
        modes = ("native", "managed", "full", "packed")
        for rep in range(args.repeats):
            for mode in modes if rep % 2 == 0 else reversed(modes):
                _, sample = consume(mode, batch)
                record["samples"].append(dict(rep=rep, **sample))
                save(args.output, record)
    record.update(status="measured", stage="complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", type=int, choices=range(1, 20))
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--allow-nvidia-code", action="store_true",
                        help="Allow the pinned NVIDIA LocateAnything implementation for case 5 only")
    args = parser.parse_args()
    if args.allow_nvidia_code and args.case != 5:
        parser.error("--allow-nvidia-code requires --case 5")
    if min(args.batches) < 1 or len(set(args.batches)) != len(args.batches):
        parser.error("batches must be distinct positive integers")
    if args.frames < 2 or args.frames % 2 or args.repeats < 1:
        parser.error("use an even positive image count and positive repeats")
    if args.case is None:
        args.output.mkdir(parents=True)
        for case in (17, 19, 16, 2, 4, 18, 7, 15, 9, 8, 6, 1, 3, 5, 10, 11, 12, 13, 14):
            try:
                subprocess.run([sys.executable, *sys.argv, "--case", str(case)],
                               env=dict(os.environ, KERAS_BACKEND="torch", YOLO_AUTOINSTALL="false"),
                               timeout=240, check=True)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                path = args.output / f"{case}.json"
                if isinstance(exc, subprocess.TimeoutExpired) and path.exists():
                    record = json.loads(path.read_text())
                    record.update(status="timeout", error="240 second process limit")
                    save(args.output, record)
                print(case, type(exc).__name__, flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.case}.json"
    if path.exists():
        parser.error("choose a fresh output directory for each attempt")
    record = dict(case=args.case, model=MODELS[args.case - 1], status="started", samples=[],
                  sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  harness=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  image=hashlib.sha256(args.image.read_bytes()).hexdigest(), python=sys.version)
    save(args.output, record)
    try:
        run(args, record)
    except Exception as exc:
        record.update(status="error", error=f"{type(exc).__name__}: {exc}"[:700])
        raise
    finally:
        save(args.output, record)
        print(args.case, record["model"], record["status"], flush=True)


if __name__ == "__main__":
    main()

"""Stage 1: Provision and verify the isolated 'torch' environment for TorchTinyYOLOV2Detect."""

import json
import subprocess

from klygo import environments, files

SLUG = "01-torch-tiny-yolov2"
PROFILE = "torch"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import importlib.metadata, json, sys, torch, torchvision, pycocotools, klygo; "
        "from klygo.models.detection.detectors.torch_tiny_yolov2 import TinyYOLOV2; "
        "m = TinyYOLOV2([[1.08, 1.19], [3.42, 4.41], [6.63, 11.38], [9.42, 5.11], [16.62, 10.52]], num_classes=2); "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
        "'pycocotools': importlib.metadata.version('pycocotools'), "
        "'cuda_available': torch.cuda.is_available(), "
        "'tiny_yolov2_params': sum(p.numel() for p in m.parameters()), "
        "'klygo_file': klygo.__file__"
        "}))"
    )
    proc = subprocess.run(
        [str(env.python), "-c", probe],
        env=env.environ,
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout.strip().splitlines()[-1])

    summary = {
        "slug": SLUG,
        "profile": PROFILE,
        "root": str(ENV_ROOT.resolve()),
        "python": str(env.python),
        "version": env.version,
        "check_ok": report["ok"],
        "issues": report["issues"],
        "probe": info,
    }
    files.save(ENV_ROOT / "environment_info.json", summary, overwrite=True, verbose=False)
    print(json.dumps(summary, indent=2))
    print("\nRun the next stages with this isolated interpreter:")
    for script in ("inference.py", "train.py", "resume.py", "reload.py", "report.py", "benchmark.py"):
        print(f'  "{env.python}" examples/lifecycle/{SLUG}/{script}')


if __name__ == "__main__":
    main()

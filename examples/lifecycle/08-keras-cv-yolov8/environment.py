"""Stage 1: Provision and verify the isolated 'keras-cv' environment for KerasCVYOLOV8Detect."""

import json
import subprocess

from klygo import environments, files

SLUG = "08-keras-cv-yolov8"
PROFILE = "keras-cv"
ENV_ROOT = files.path("artifacts") / "lifecycle" / SLUG


def main() -> None:
    env = environments.install(PROFILE, root=ENV_ROOT, verbose=True)
    report = env.check()
    if not report["ok"]:
        raise RuntimeError(f"Environment check failed: {report['issues']}")

    probe = (
        "import json, os, sys; "
        "os.environ['KERAS_BACKEND'] = 'torch'; "
        "import keras, keras_cv, torch, torchvision, tensorflow, klygo; "
        "print(json.dumps({"
        "'python': sys.executable, "
        "'python_version': '.'.join(map(str, sys.version_info[:3])), "
        "'keras': keras.__version__, "
        "'keras_cv': keras_cv.__version__, "
        "'keras_backend': keras.backend.backend(), "
        "'torch': torch.__version__, "
        "'torchvision': torchvision.__version__, "
        "'tensorflow': tensorflow.__version__, "
        "'cuda_available': torch.cuda.is_available(), "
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

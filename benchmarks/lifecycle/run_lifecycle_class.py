"""Reusable lifecycle runner for verifying a single class in its isolated environment."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from klygo import environments, files


def _run(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> tuple[int, float, str, str]:
    t0 = time.monotonic()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    return proc.returncode, round(time.monotonic() - t0, 2), proc.stdout, proc.stderr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--slug", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--stages", nargs="+", default=["inference", "train", "resume", "reload", "report", "benchmark"])
    parser.add_argument("--unit-tests", nargs="*", default=[
        "test.environments.test_lifecycle_policies",
        "test.environments.test_environments",
        "test.environments.test_core_sync",
        "test.models.test_optional_dependencies",
    ])
    args = parser.parse_args()

    repo = Path.cwd()
    root = files.path("artifacts") / "lifecycle" / args.slug
    base_env = {**dict(**__import__("os").environ), "PYTHONPATH": str(repo), "MPLBACKEND": "Agg"}

    # Meta
    rc_sha, _, sha_out, _ = _run(["git", "rev-parse", "--short", "HEAD"], cwd=repo)
    rc_gpu, _, gpu_out, _ = _run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        cwd=repo,
    )
    meta = {
        "sha": sha_out.strip() if rc_sha == 0 else "unknown",
        "gpu": gpu_out.strip() if rc_gpu == 0 else "cpu",
        "os": platform.platform(),
        "host_python": platform.python_version(),
    }
    print(f"META: {json.dumps(meta)}", flush=True)

    # 1. Unit tests
    unit_summary = {}
    if args.unit_tests:
        rc, dt, out, err = _run([sys.executable, "-m", "unittest", *args.unit_tests, "-v"], cwd=repo, env=base_env)
        tail = (err or out).strip().splitlines()[-3:]
        unit_summary = {"returncode": rc, "duration_s": dt, "tail": tail}
        print(f"UNIT_TESTS: rc={rc} ({dt}s) | {' ; '.join(tail)}", flush=True)
        if rc != 0:
            print((err or out)[-2000:], flush=True)
            sys.exit(rc)

    # 2. Clean Stage 1 (environment.py)
    files.remove(root, missing_ok=True)
    rc, dt, out, err = _run([sys.executable, f"examples/lifecycle/{args.slug}/environment.py"], cwd=repo, env=base_env)
    print(f"STAGE environment: rc={rc} ({dt}s)", flush=True)
    if rc != 0:
        print(out[-1500:], flush=True)
        print(err[-1500:], flush=True)
        sys.exit(rc)

    env_info = files.load(root / "environment_info.json", verbose=False)
    env_py = env_info["python"]

    # 3. Reuse + Repair checks
    env_reuse = environments.install(args.profile, policy="reuse", root=root, verbose=False)
    assert str(env_reuse.python) == env_py, "reuse returned different python"

    marker = env_reuse.path / "unmanaged_keep.txt"
    marker.write_text("ok", encoding="utf-8")
    env_repair = environments.install(args.profile, policy="repair", root=root, verbose=False)
    assert marker.read_text(encoding="utf-8") == "ok", "repair removed unmanaged file"
    assert env_repair.check()["ok"], "check failed after repair"
    print("ENV_POLICIES: reuse=PASS repair=PASS check=PASS", flush=True)

    pkgs_before = sorted((p["name"], p["version"]) for p in env_repair.dependencies)
    child_env = {**env_repair.environ, "PYTHONPATH": str(repo), "MPLBACKEND": "Agg"}

    # 4. Stages 2..7 in separate fresh subprocesses
    stage_results = {}
    for stage in args.stages:
        rc, dt, out, err = _run([env_py, f"examples/lifecycle/{args.slug}/{stage}.py"], cwd=repo, env=child_env)
        stage_results[stage] = {"returncode": rc, "duration_s": dt}
        print(f"STAGE {stage}: rc={rc} ({dt}s)", flush=True)
        if rc != 0:
            print(f"--- {stage} STDOUT ---\n{out[-1500:]}", flush=True)
            print(f"--- {stage} STDERR ---\n{err[-1500:]}", flush=True)
            sys.exit(rc)

    pkgs_after = sorted((p["name"], p["version"]) for p in env_repair.dependencies)
    pkgs_unchanged = pkgs_before == pkgs_after
    print(f"PKGS_UNCHANGED: {pkgs_unchanged} (count={len(pkgs_after)})", flush=True)

    bundle = {
        "slug": args.slug,
        "profile": args.profile,
        "meta": meta,
        "unit_tests": unit_summary,
        "reuse_ok": True,
        "repair_ok": True,
        "pkgs_unchanged": pkgs_unchanged,
        "pkgs_count": len(pkgs_after),
        "environment_info": env_info,
        "stages": stage_results,
        "stage_payloads": {},
    }
    for stage in args.stages:
        p = root / "runs" / f"{stage}_result.json"
        if p.is_file():
            bundle["stage_payloads"][stage] = files.load(p, verbose=False)

    out_path = Path(f"/tmp/{args.slug}_bundle.json")
    out_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"ALL_STAGES_PASS | saved={out_path}", flush=True)
    # Print compact one-line summary for each stage payload so it is immediately readable
    for stage, payload in bundle["stage_payloads"].items():
        print(f"PAYLOAD {stage}: {json.dumps(payload)}", flush=True)


if __name__ == "__main__":
    main()

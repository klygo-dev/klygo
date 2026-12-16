"""Independent Python environment management and shared resource reuse."""

import builtins as _builtins
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, NamedTuple, Optional, Sequence

from klygo import validators
from klygo.utils._logging import _LogSession, _validate_logging
from .base import Environment
from .conda import CondaEnvironment
from .system import SystemEnvironment
from .venv import VenvEnvironment
from ._configuration import (
    clean_environments,
    export_environment,
    load_configuration_spec,
    remove_environments,
)
from ._core_sync import is_managed, origin_python, synchronize
from ._dependencies import _ensure_system_allowed, install_packages, run_post_install
from ._display import installation_output
from ._fingerprint import actual_fingerprint, config_fingerprint
from ._locking import file_lock
from ._native import (
    create_conda_prefix,
    create_venv_prefix,
    detect_prefix_type,
    is_executable_python,
    query_interpreter,
    resolve_python_executable,
)
from ._profiles import get_profile, list_profiles
from ._registry import EnvironmentRegistry
from ._resources import cache, ensure_layout, layout_paths, resource_env_vars
from ._security import EnvironmentError, SecurityError, ValidationError, validate_env_name, validate_safe_path
from ._validation import preflight_check

class _BenchmarkInstall(NamedTuple):
    session: _LogSession
    on_created: Callable[[str, dict[str, Any]], None]


class _ProfileSetup(NamedTuple):
    steps: list
    session: _LogSession


_benchmark_install: ContextVar[Optional[_BenchmarkInstall]] = ContextVar("klygo_benchmark_install", default=None)
_profile_setup: ContextVar[Optional[_ProfileSetup]] = ContextVar("klygo_profile_setup", default=None)


def _creation_origin(registry, prefix):
    for record in registry.list_records():
        if (not is_managed(record) and record.get("canonical_prefix")
                and Path(record["canonical_prefix"]).resolve() == prefix):
            raise ValidationError(
                "The requested prefix belongs to an externally registered environment.",
                code="ENV_EXTERNAL",
            )
    return origin_python(registry)


def _finish_creation(env, log_path):
    setup = _profile_setup.get()
    record = env._registry.set_state(env.name, "INSTALLING", python_executable=str(env.python))
    activation = env._child_environ()
    offline = record.get("core_offline", False)
    steps = setup.steps if setup else []
    origin, info = synchronize(env, record, activation, offline=offline, check_graph=not steps)
    if steps:
        setup.session.event("POST", f"Running post-install steps | {env.name}", scope=env.name)
        run_post_install(
            prefix=env.path, python_exe=env.python, steps=steps,
            env=activation, log_path=log_path, offline=offline,
        )
        origin, info = synchronize(env, record, activation, validate_only=True)
    if setup is not None:
        setup.session.event("CHK", f"Core requirements verified | {env.name}", scope=env.name)
    fingerprint = actual_fingerprint(
        python_executable=info["executable"], python_version=info["version"],
        packages=info["packages"],
    )
    env._registry.set_state(
        env.name, "READY", python_executable=str(env.python),
        core_origin=origin, core_sync_failed=False,
        actual_fingerprint=fingerprint, profile_post_install=setup.steps if setup else None,
    )

__all__ = [
    "Environment",
    "SystemEnvironment",
    "VenvEnvironment",
    "CondaEnvironment",
    "venv",
    "conda",
    "install",
    "register",
    "unregister",
    "get",
    "list",
    "current",
    "exists",
    "remove",
    "export",
    "load",
    "clean",
    "cache",
]


def _instantiate_from_record(rec: dict[str, Any], *, root: Optional[Path] = None) -> Environment:
    env_type = rec["type"]
    name = rec["name"]
    prefix = Path(rec["canonical_prefix"])
    python_exe = Path(rec["python_executable"]) if rec.get("python_executable") else None
    reg = EnvironmentRegistry(root)
    if env_type == "system":
        return SystemEnvironment(name=name, python_exe=python_exe, root=root, registry=reg)
    if env_type == "venv":
        return VenvEnvironment(
            name=name,
            path=prefix,
            backend=rec.get("creator", "uv"),
            python_exe=python_exe,
            root=root,
            registry=reg,
        )
    if env_type == "conda":
        return CondaEnvironment(
            name=name,
            path=prefix,
            backend=rec.get("creator", "conda"),
            python_exe=python_exe,
            root=root,
            registry=reg,
        )
    raise ValueError(f"Unknown environment type in registry: {env_type!r}")


def current(*, root: Optional[Path] = None) -> SystemEnvironment:
    """Return a SystemEnvironment wrapping the current Python interpreter without creating a prefix."""
    return SystemEnvironment(root=root)


def exists(name: str, *, root: Optional[Path] = None) -> bool:
    """Return True if ``name`` is registered."""
    return EnvironmentRegistry(root).exists(name)


def get(name: str, *, root: Optional[Path] = None) -> Environment:
    """Look up a registered environment and verify managed Core dependencies."""
    rec = EnvironmentRegistry(root).get_record(name)
    env = _instantiate_from_record(rec, root=root)
    env._ensure_core()
    return env


def list(*, root: Optional[Path] = None) -> _builtins.list[Environment]:
    """List all registered environments."""
    return [_instantiate_from_record(rec, root=root) for rec in EnvironmentRegistry(root).list_records()]


def venv(
    name: str,
    python: Optional[str] = None,
    path: Optional[str | Path] = None,
    backend: str = "uv",
    dependencies: Optional[Sequence[str]] = None,
    *,
    inherit: bool = False,
    offline: bool = False,
    seed: bool = False,
    root: Optional[Path] = None,
) -> VenvEnvironment:
    """Create and register a VenvEnvironment using ``uv``, ``venv``, or ``virtualenv``."""
    validate_env_name(name)
    if inherit:
        raise ValueError("Managed virtual environments require inherit=False.")
    paths = ensure_layout(root)
    prefix = validate_safe_path(path) if path is not None else (paths["environments"] / name).resolve()
    reg = EnvironmentRegistry(root)
    lock_path = paths["locks"] / f"env-{name}.lock"
    reqs = _builtins.list(dependencies or ())

    preflight_check(prefix=prefix, creator=backend, manager="uv")
    cfg_fp = config_fingerprint(mode="venv", python=python, backend=backend, requirements=reqs, inherit=inherit)

    with file_lock(lock_path):
        origin = _creation_origin(reg, prefix)
        reg.upsert(
            name,
            {
                "canonical_prefix": str(prefix),
                "ownership": path is None,
                "managed": True,
                "core_origin": origin,
                "core_offline": offline,
                "core_sync_failed": False,
                "type": "venv",
                "creator": backend,
                "manager": "uv pip",
                "inherit": inherit,
                "requirements": reqs,
                "config_fingerprint": cfg_fp,
                "state": "CREATING",
            },
        )
        try:
            create_venv_prefix(
                prefix,
                creator=backend,
                python=python,
                inherit=inherit,
                seed=seed,
                offline=offline,
                env={**os.environ, **resource_env_vars(root)},
                log_path=paths["logs"] / f"{name}.log",
            )
            exe = resolve_python_executable(prefix, env_type="venv")
            if exe is None:
                raise ValidationError(f"Venv created at {prefix} without a Python executable.", code="INTERPRETER_MISSING")
            created = VenvEnvironment(name=name, path=prefix, backend=backend, python_exe=exe, root=root, registry=reg)
            if reqs:
                setup = _profile_setup.get()
                if setup is not None:
                    setup.session.event("INST", f"Installing dependencies | {name}", scope=name)
                reg.set_state(name, "INSTALLING", python_executable=str(exe))
                install_packages(
                    env_type="venv",
                    prefix=prefix,
                    python_exe=exe,
                    packages=reqs,
                    offline=offline,
                    env=created._child_environ(),
                    log_path=paths["logs"] / f"{name}.log",
                )
            _finish_creation(created, paths["logs"] / f"{name}.log")
        except BaseException:
            reg.set_state(name, "BROKEN")
            raise
    return created


def conda(
    name: str,
    python: Optional[str] = None,
    path: Optional[str | Path] = None,
    backend: str = "conda",
    dependencies: Optional[Sequence[str]] = None,
    channels: Optional[Sequence[str]] = None,
    *,
    offline: bool = False,
    root: Optional[Path] = None,
) -> CondaEnvironment:
    """Create and register a CondaEnvironment using ``conda``, ``mamba``, or ``micromamba``."""
    validate_env_name(name)
    paths = ensure_layout(root)
    prefix = validate_safe_path(path) if path is not None else (paths["environments"] / name).resolve()
    reg = EnvironmentRegistry(root)
    lock_path = paths["locks"] / f"env-{name}.lock"
    reqs = _builtins.list(dependencies or ())
    chans = _builtins.list(channels or ("conda-forge",))

    preflight_check(prefix=prefix, creator=backend, manager="conda")
    cfg_fp = config_fingerprint(
        mode="conda",
        python=python,
        backend=backend,
        requirements=reqs,
        channels=chans,
    )

    with file_lock(lock_path):
        origin = _creation_origin(reg, prefix)
        reg.upsert(
            name,
            {
                "canonical_prefix": str(prefix),
                "ownership": path is None,
                "managed": True,
                "core_origin": origin,
                "core_offline": offline,
                "core_sync_failed": False,
                "type": "conda",
                "creator": backend,
                "manager": "conda",
                "channels": chans,
                "requirements": reqs,
                "config_fingerprint": cfg_fp,
                "state": "CREATING",
            },
        )
        try:
            create_conda_prefix(
                prefix,
                creator=backend,
                python=python,
                channels=chans,
                offline=offline,
                env={**os.environ, **resource_env_vars(root)},
                log_path=paths["logs"] / f"{name}.log",
            )
            exe = resolve_python_executable(prefix, env_type="conda")
            if exe is None:
                raise ValidationError(f"Conda prefix at {prefix} has no Python interpreter.", code="INTERPRETER_MISSING")
            created = CondaEnvironment(name=name, path=prefix, backend=backend, python_exe=exe, root=root, registry=reg)
            if reqs:
                setup = _profile_setup.get()
                if setup is not None:
                    setup.session.event("INST", f"Installing dependencies | {name}", scope=name)
                reg.set_state(name, "INSTALLING", python_executable=str(exe))
                install_packages(
                    env_type="conda",
                    prefix=prefix,
                    python_exe=exe,
                    packages=reqs,
                    channels=chans,
                    offline=offline,
                    env=created._child_environ(),
                    log_path=paths["logs"] / f"{name}.log",
                )
            _finish_creation(created, paths["logs"] / f"{name}.log")
        except BaseException:
            reg.set_state(name, "BROKEN")
            raise
    return created


def register(name: str, path: str | Path, *, root: Optional[Path] = None) -> Environment:
    """Detect and register an existing prefix without claiming deletion ownership."""
    validate_env_name(name)
    prefix = validate_safe_path(path, must_exist=True)
    detected = detect_prefix_type(prefix)
    if detected is None:
        raise ValidationError(
            f"Could not detect Venv (pyvenv.cfg) or Conda (conda-meta) structure at {prefix}.",
            code="UNKNOWN_PREFIX",
        )
    exe = resolve_python_executable(prefix, env_type=detected)
    if exe is None:
        raise ValidationError(f"No Python interpreter found inside {prefix}.", code="INTERPRETER_MISSING")
    info = query_interpreter(exe)
    act_fp = actual_fingerprint(
        python_executable=info["executable"],
        python_version=info["version"],
        packages=info["packages"],
    )
    reg = EnvironmentRegistry(root)
    with file_lock(layout_paths(root)["locks"] / f"env-{name}.lock"):
        rec = reg.upsert(
            name,
            {
                "canonical_prefix": str(prefix),
                "ownership": False,
                "managed": False,
                "type": detected,
                "creator": detected,
                "manager": "uv pip" if detected == "venv" else "conda",
                "python_executable": str(exe),
                "actual_fingerprint": act_fp,
                "state": "READY",
            },
        )
    return _instantiate_from_record(rec, root=root)


def unregister(name: str, *, root: Optional[Path] = None) -> dict[str, Any]:
    """Remove environment metadata from the registry without deleting prefix data."""
    validate_env_name(name)
    with file_lock(layout_paths(root)["locks"] / f"env-{name}.lock"):
        return EnvironmentRegistry(root).remove_record(name)


def install(
    profile: str | Sequence[str],
    *,
    mode: str = "venv",
    backend: Optional[str] = None,
    workers: int = 1,
    policy: str = "reuse",
    inherit: bool = False,
    offline: bool = False,
    allow_system_mutation: bool = False,
    root: Optional[Path] = None,
    verbose: bool = True,
    max_log_lines: int = 25,
    log_interval: float = 1,
    log_timezone: Any = None,
    log_color: bool = False,
    save_logs: bool = True,
) -> Environment | _builtins.list[Environment]:
    """Install one or more profiles into independent environments.

    Parameters
    ----------
    profile : str or sequence of str
        Registered profile names, or 'all'.
    verbose : bool, default=True
        Display installation events.
    max_log_lines : int, default=25
        Maximum lines retained by the live display.
    log_interval : float, default=1
        Time between live display refreshes in seconds.
    log_timezone : float or datetime.tzinfo, optional
        UTC hour offset or timezone. Defaults to local time.
    log_color : bool, default=False
        Color the event tags.
    save_logs : bool, default=True
        Append subprocess output to per-environment log files.

    Returns
    -------
    Environment or list of Environment
        Installed or reused environments in the requested order.
    """
    _validate_logging(max_log_lines, log_interval, log_timezone, log_color)
    validators.validate_type(verbose, bool, "verbose")
    validators.validate_type(save_logs, bool, "save_logs")
    names = list_profiles() if profile == "all" else [profile] if isinstance(profile, str) else _builtins.list(profile)
    if mode in {"conda", "venv"} and inherit:
        raise ValueError("Managed environments require inherit=False.")
    if mode not in {"venv", "conda", "system"}:
        raise ValueError(f"Unsupported environment mode {mode!r}; expected 'venv', 'conda', or 'system'.")
    if policy not in {"reuse", "repair", "recreate"}:
        raise ValueError(f"Unsupported policy {policy!r}; expected 'reuse', 'repair', or 'recreate'.")

    benchmark = _benchmark_install.get()

    def install_profile(name, session):
        reg = EnvironmentRegistry(root)
        try:
            record = reg.get_record(name) if mode != "system" else None
        except KeyError:
            record = None
        custom = benchmark is not None and record is not None and name not in list_profiles()
        spec = {} if custom else get_profile(name)
        deps = _builtins.list(spec.get("dependencies", ()))
        steps = _builtins.list(spec.get("post_install", ()))
        python = spec.get("python")
        started = time.monotonic()

        if mode == "system":
            env = current(root=root)
            required_parts = str(python).split(".")
            if spec.get("python_locked") and python and env.version.split(".")[:len(required_parts)] != required_parts:
                raise ValidationError(
                    f"Profile {name!r} locks Python {python}, but system is {env.version}.",
                    code="PYTHON_MISMATCH",
                    remediation="Use mode='venv' or mode='conda' instead of mode='system'.",
                )
            with file_lock(env._lock_path(), timeout=600):
                session.event("INST", f"Installing dependencies | {name}", scope=name)
                if steps:
                    _ensure_system_allowed("system", allow_system_mutation, pep668=False)
                    activation = env.environ
                    info = query_interpreter(env.python, env=activation)
                    _ensure_system_allowed("system", allow_system_mutation, bool(info.get("pep668")))
                env.install(deps, offline=offline, allow_system_mutation=allow_system_mutation)
                if steps:
                    session.event("POST", f"Running post-install steps | {name}", scope=name)
                    run_post_install(
                        prefix=env.path, python_exe=env.python, steps=steps,
                        env=activation, log_path=env._log_path(), offline=offline,
                        system=info["prefix"] == info["base_prefix"],
                    )
            session.event("DONE", f"Environment ready | {name}", seconds=time.monotonic() - started, scope=name)
            return env

        if record is not None:
            state = record.get("state")
            effective_backend = backend or ("uv" if mode == "venv" else "conda")
            expected_cfg_fp = (
                None
                if custom
                else config_fingerprint(
                    mode=mode,
                    python=python,
                    backend=effective_backend,
                    requirements=deps,
                    inherit=inherit if mode == "venv" else False,
                    channels=("conda-forge",) if mode == "conda" else (),
                )
            )
            prefix_path = Path(record["canonical_prefix"]).resolve()
            detected_type = detect_prefix_type(prefix_path) if prefix_path.exists() else None
            existing_exe = (
                resolve_python_executable(prefix_path, env_type=record.get("type", mode))
                if prefix_path.exists()
                else None
            )
            if policy == "reuse":
                not_ready = state != "READY" and not (state == "DIRTY" and record.get("core_sync_failed"))
                post_drift = (record.get("profile_post_install") or []) != (steps or [])
                cfg_drift = (
                    expected_cfg_fp is not None
                    and record.get("config_fingerprint") is not None
                    and record.get("config_fingerprint") != expected_cfg_fp
                )
                prefix_broken = (
                    not prefix_path.exists()
                    or (record.get("type") != "system" and detected_type != record.get("type"))
                    or existing_exe is None
                )
                if not_ready or post_drift or cfg_drift or prefix_broken:
                    if not_ready or prefix_broken:
                        reason = f"incomplete (state={state!r})"
                        code = "ENV_NOT_READY"
                    else:
                        reason = "profile configuration changed"
                        code = "ENV_CONFIG_DRIFT"
                    raise EnvironmentError(
                        f"Existing environment {name!r} cannot be reused ({reason}); use policy='repair' or policy='recreate'.",
                        code=code,
                    )
                env = _instantiate_from_record(record, root=root)
                env._ensure_core(offline=offline)
                if benchmark is None:
                    session.event("USE", f"Reusing environment | {name}", seconds=time.monotonic() - started, scope=name)
                return env
            if policy == "repair":
                if not is_managed(record):
                    raise ValidationError(
                        f"Environment {name!r} is externally registered and cannot be repaired.",
                        code="ENV_EXTERNAL",
                    )
                if (
                    record.get("type") == mode
                    and detected_type == mode
                    and existing_exe is not None
                    and is_executable_python(existing_exe)
                ):
                    session.event("REPR", f"Repairing environment | {name}", scope=name)
                    token = _profile_setup.set(_ProfileSetup(steps, session))
                    paths = ensure_layout(root)
                    log_path = paths["logs"] / f"{name}.log"
                    try:
                        with file_lock(paths["locks"] / f"env-{name}.lock"):
                            reg.upsert(
                                name,
                                {
                                    **record,
                                    "python_executable": str(existing_exe),
                                    "core_offline": offline,
                                    "core_sync_failed": False,
                                    "requirements": deps,
                                    "config_fingerprint": expected_cfg_fp or record.get("config_fingerprint"),
                                    "state": "INSTALLING",
                                },
                            )
                            env = _instantiate_from_record(reg.get_record(name), root=root)
                            if deps:
                                session.event("INST", f"Installing dependencies | {name}", scope=name)
                                install_packages(
                                    env_type=mode,
                                    prefix=prefix_path,
                                    python_exe=existing_exe,
                                    packages=deps,
                                    channels=record.get("channels", ("conda-forge",)) if mode == "conda" else (),
                                    offline=offline,
                                    env=env._child_environ(),
                                    log_path=log_path,
                                )
                            _finish_creation(env, log_path)
                    except BaseException:
                        reg.set_state(name, "BROKEN")
                        raise
                    finally:
                        _profile_setup.reset(token)
                    if benchmark is None:
                        session.event("DONE", f"Environment ready | {name}", seconds=time.monotonic() - started, scope=name)
                    return env
                if record.get("ownership", True):
                    remove(name, root=root)
                else:
                    raise EnvironmentError(
                        f"Existing environment {name!r} at {prefix_path} has a broken prefix and is not owned by Klygo.",
                        code="ENV_NOT_OWNED",
                    )
            if policy == "recreate":
                remove(name, root=root)

        python_label = f" | Python {python}" if python else ""
        session.event("INIT", f"Creating environment | {name}{python_label}", scope=name)
        token = _profile_setup.set(_ProfileSetup(steps, session))
        try:
            if mode == "venv":
                env = venv(name, python=python, backend=backend or "uv", dependencies=deps,
                           inherit=inherit, offline=offline, root=root)
            else:
                env = conda(name, python=python, backend=backend or "conda", dependencies=deps,
                            offline=offline, root=root)
        finally:
            _profile_setup.reset(token)
            if benchmark is not None and record is None:
                try:
                    created_record = reg.get_record(name)
                except KeyError:
                    pass
                else:
                    benchmark.on_created(name, created_record)
        if benchmark is None:
            session.event("DONE", f"Environment ready | {name}", seconds=time.monotonic() - started, scope=name)
        return env

    def install_all(session):
        def install_one(name):
            validate_env_name(name)
            with installation_output(session, save_logs):
                if mode == "system":
                    return install_profile(name, session)
                lock = ensure_layout(root)["locks"] / f"profile-{name}.lock"
                with file_lock(lock, timeout=600):
                    return install_profile(name, session)

        if isinstance(profile, str) and profile != "all":
            return install_one(names[0])
        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                return _builtins.list(pool.map(install_one, names))
        return [install_one(name) for name in names]

    if benchmark is not None:
        return install_all(benchmark.session)
    with _LogSession(verbose, max_log_lines, log_interval, log_timezone=log_timezone, log_color=log_color) as session:
        return install_all(session)



def remove(
    name: Optional[str] = None,
    *,
    all: bool = False,
    dry_run: bool = False,
    root: Optional[Path] = None,
) -> dict[str, Any]:
    """Delete owned inactive environments."""
    return remove_environments(name=name, all=all, dry_run=dry_run, root=root)


def export(
    name: str,
    path: str | Path,
    *,
    overwrite: bool = False,
    include_secrets: bool = False,
    root: Optional[Path] = None,
) -> Path:
    """Export a registered environment's configuration to ``path``."""
    env = get(name, root=root)
    return export_environment(env, path, overwrite=overwrite, include_secrets=include_secrets)


def load(
    path: str | Path,
    *,
    name: Optional[str] = None,
    mode: Optional[str] = None,
    backend: Optional[str] = None,
    root: Optional[Path] = None,
) -> Environment:
    """Restore an environment from an exported directory, requirements.txt, environment.yml, or pyproject.toml."""
    spec = load_configuration_spec(path)
    env_name = name or spec["name"]
    target_mode = mode or spec["kind"]
    if target_mode == "conda":
        env = conda(
            name=env_name,
            python=spec.get("python"),
            backend=backend or "conda",
            dependencies=spec.get("dependencies"),
            channels=spec.get("channels"),
            root=root,
        )
        if spec.get("pip_dependencies"):
            env.install(spec["pip_dependencies"], source="pip")
    else:
        env = venv(
            name=env_name,
            python=spec.get("python"),
            backend=backend or "uv",
            dependencies=spec.get("dependencies"),
            root=root,
        )
    for k, v in spec.get("variables", {}).items():
        env.set(k, v)
    return env


def clean(*, dry_run: bool = False, root: Optional[Path] = None) -> dict[str, Any]:
    """Safely clean failed prefixes and temporary caches."""
    return clean_environments(dry_run=dry_run, root=root)

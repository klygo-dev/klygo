"""Synchronize the installed Klygo distribution and its Core requirements."""

from collections import deque
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

from klygo import files
from ._dependencies import check_dependency_graph
from ._display import run_logged_command
from ._locking import active_leases
from ._native import query_interpreter, require_tool
from ._resources import layout_paths
from ._security import ValidationError


_CORE_EXTRAS = ("cupy", "py7zr", "rarfile")


def is_managed(record):
    return record.get("type") in {"venv", "conda"} and record.get("managed", record.get("ownership", False))


def origin_python(registry):
    """Use the original interpreter when management is invoked in a managed prefix."""
    current = files.resolve(sys.prefix)
    for record in registry.list_records():
        if is_managed(record) and files.resolve(record["canonical_prefix"]) == current:
            if origin := record.get("core_origin"):
                return origin
            raise ValidationError(
                "This managed environment has no recorded origin. Open it from the root interpreter first.",
                code="CORE_ORIGIN_UNKNOWN",
            )
    return str(files.path(sys.executable).absolute())


def _inventory(info):
    packages = {}
    for package in info["packages"]:
        packages.setdefault(canonicalize_name(package["name"]), package)
    return packages


def _requirements(package, markers, extras=()):
    for value in package.get("requires", ()):
        requirement = Requirement(value)
        if requirement.marker is None or any(
            requirement.marker.evaluate({**markers, "extra": extra}) for extra in ("", *extras)
        ):
            requirement.marker = None
            yield requirement


def _python_supported(package, markers):
    version = package.get("requires_python")
    return not version or SpecifierSet(version).contains(markers["python_full_version"], prereleases=True)


def _problems(requirements, packages, markers):
    """Check declared requirements and enabled dependency extras in the target snapshot."""
    pending = deque(requirements)
    checked = set()
    problems = []
    while pending:
        requirement = pending.popleft()
        name = canonicalize_name(requirement.name)
        key = (name, str(requirement.specifier), requirement.url, frozenset(requirement.extras))
        if key in checked:
            continue
        checked.add(key)
        package = packages.get(name)
        if (package is None
                or not requirement.specifier.contains(package["version"], prereleases=True)
                or not _python_supported(package, markers)
                or (requirement.url and (package.get("source") or {}).get("url") != requirement.url)):
            problems.append(f"{requirement.name}{requirement.specifier}")
            continue
        pending.extend(_requirements(package, markers, requirement.extras))
    return problems


def _core_requirements(package, origin, target):
    origin_markers, target_markers = origin["markers"], target["markers"]
    if not _python_supported(package, target_markers):
        raise ValidationError(
            f"Klygo {package['version']} requires Python {package['requires_python']}, "
            f"but the target uses Python {target['version']}.",
            code="CORE_PYTHON_MISMATCH",
        )
    origin_packages = _inventory(origin)
    origin_base = set(_requirements(package, origin_markers))
    target_base = set(_requirements(package, target_markers))
    requirements = target_base.copy()
    for extra in _CORE_EXTRAS:
        origin_extra = set(_requirements(package, origin_markers, (extra,))) - origin_base
        if not origin_extra or _problems(origin_extra, origin_packages, origin_markers):
            continue
        target_extra = set(_requirements(package, target_markers, (extra,))) - target_base
        if not target_extra:
            raise ValidationError(
                f"Installed Core extra {extra!r} is unavailable in the target interpreter.",
                code="CORE_EXTRA_UNAVAILABLE",
            )
        requirements.update(target_extra)
    return sorted(requirements, key=str)


def _source_identity(source):
    if not source:
        return None
    if "vcs_info" in source:
        vcs = source["vcs_info"]
        return source["url"], source.get("subdirectory"), vcs.get("vcs"), vcs.get("commit_id")
    if "dir_info" in source:
        return source["url"], source.get("subdirectory"), bool(source["dir_info"].get("editable"))
    return source["url"], source.get("subdirectory"), _archive_hash(source.get("archive_info", {}))


def _archive_hash(archive):
    hashes = archive.get("hashes", {})
    if "sha256" in hashes:
        return "sha256", hashes["sha256"]
    if hashes:
        return min(hashes.items())
    if archive.get("hash") and "=" in archive["hash"]:
        return tuple(archive["hash"].split("=", 1))
    return None


def _same_source(origin, target):
    origin_identity = _source_identity(origin)
    target_identity = _source_identity(target)
    if (origin and target and "archive_info" in origin and "archive_info" in target
            and origin_identity[-1] is None):
        return origin_identity[:-1] == target_identity[:-1]
    return origin_identity == target_identity


def _same_installation(origin, target):
    return bool(target and Version(origin["version"]) == Version(target["version"])
                and _same_source(origin.get("source"), target.get("source"))
                and set(map(Requirement, origin.get("requires", ())))
                == set(map(Requirement, target.get("requires", ()))))


def _source_args(package):
    source = package.get("source")
    if not source:
        return [f"klygo=={package['version']}"]
    url = source["url"]
    if "vcs_info" in source:
        vcs = source["vcs_info"]
        if vcs.get("vcs") != "git" or not vcs.get("commit_id"):
            raise ValidationError("The recorded Klygo VCS source cannot be reproduced.", code="CORE_SOURCE_UNSUPPORTED")
        parts = urlsplit(url)
        url = urlunsplit(parts._replace(scheme=f"git+{parts.scheme}", path=f"{parts.path}@{vcs['commit_id']}"))
    parts = urlsplit(url)
    params = dict(parse_qsl(parts.fragment))
    if subdirectory := source.get("subdirectory"):
        params["subdirectory"] = subdirectory
    if "archive_info" in source:
        digest = _archive_hash(source["archive_info"])
        if digest:
            params[digest[0]] = digest[1]
    if params:
        url = urlunsplit(parts._replace(fragment=urlencode(params)))
    if source.get("dir_info", {}).get("editable"):
        return ["--editable", url]
    return [f"klygo @ {url}"]


def synchronize(env, record, activation, *, offline=False, validate_only=False, check_graph=True):
    """Inspect, align and verify a managed prefix while its environment lock is held."""
    if record.get("inherit"):
        raise ValidationError(
            "Core synchronization requires an isolated virtual environment. Recreate it with inherit=False.",
            code="CORE_REQUIRES_ISOLATION",
        )
    origin_executable = record.get("core_origin") or origin_python(env._registry)
    origin = query_interpreter(files.path(origin_executable), distribution_metadata=True)
    if files.resolve(origin["prefix"]) == env.path:
        raise ValidationError("The root and target interpreters must be different.", code="CORE_ORIGIN_INVALID")
    package = _inventory(origin).get("klygo")
    if package is None:
        raise ValidationError(
            "Install Klygo in the root interpreter before synchronizing managed environments.",
            code="CORE_ORIGIN_MISSING",
        )

    def inspect_target():
        info = query_interpreter(env.python, env=activation, distribution_metadata=True)
        if files.resolve(info["prefix"]) != env.path:
            raise ValidationError("The target interpreter does not belong to its managed prefix.", code="CORE_TARGET_INVALID")
        if info.get("inherited_site_packages"):
            raise ValidationError(
                "The target inherits system site-packages. Recreate it with inherit=False.",
                code="CORE_REQUIRES_ISOLATION",
            )
        packages = _inventory(info)
        requirements = _core_requirements(package, origin, info)
        return info, requirements, _same_installation(package, packages.get("klygo")), _problems(
            requirements, packages, info["markers"],
        )

    info, requirements, same, problems = inspect_target()
    if same and not problems and not record.get("core_sync_failed") and not validate_only:
        return origin_executable, info

    if not validate_only and (not same or problems):
        if files.resolve(sys.prefix) == env.path or active_leases(layout_paths(env._root)["locks"], env.name):
            raise ValidationError(
                f"Stop active processes using environment {env.name!r} before synchronizing Core.",
                code="CORE_ENV_IN_USE",
            )
        uv = require_tool("uv", remediation="Install uv to synchronize Core dependencies.")
        argv = [uv, "pip", "install", "--python", str(env.python)]
        if offline:
            argv.append("--offline")
        if not same:
            argv.extend(["--reinstall-package", "klygo", *_source_args(package)])
        argv.extend(str(requirement) for requirement in requirements)
        rc, output = run_logged_command(
            argv, env=activation, env_name=env.name, job_name="install", log_path=env._log_path(),
        )
        if rc:
            details = "\n".join(output[-10:])
            raise ValidationError(
                f"Core synchronization failed for {env.name!r} (exit {rc}): {details}",
                code="CORE_INSTALL_FAILED",
            )
        info, _, same, problems = inspect_target()

    if not same or problems:
        details = ", ".join(problems) if same else "Klygo version, source or dependency metadata differs from the root"
        raise ValidationError(f"Core verification failed for {env.name!r}: {details}.", code="CORE_MISMATCH")
    if not check_graph:
        return origin_executable, info
    ok, details = check_dependency_graph(
        env_type="venv", prefix=env.path, python_exe=env.python, env=activation,
    )
    if not ok:
        raise ValidationError(
            f"Core dependency conflict in {env.name!r}: {details}",
            code="CORE_DEPENDENCY_CONFLICT",
        )
    return origin_executable, info

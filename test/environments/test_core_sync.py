"""Managed Core synchronization across origin and target interpreters."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

from packaging.markers import default_environment

from klygo import environments, files
from klygo.environments import _core_sync
from klygo.environments._registry import EnvironmentRegistry
from klygo.environments._security import SecurityError, ValidationError


def distribution(name, version="1", *, requires=(), source=None, requires_python=None):
    return {
        "name": name, "version": version, "requires": list(requires),
        "source": source, "requires_python": requires_python,
    }


def snapshot(python, prefix, packages, *, version="3.12.1"):
    markers = default_environment()
    markers.update(python_full_version=version, python_version=".".join(version.split(".")[:2]))
    return {
        "executable": str(python), "prefix": str(prefix), "version": version,
        "markers": markers, "packages": packages,
    }


class TestManagedCore(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = files.path(temporary.name)
        self.registry = EnvironmentRegistry(self.root / "registry")
        self.prefix = self.root / "prefix"
        self.python = self.prefix / "python"
        self.origin_prefix = self.root / "origin"
        self.origin = self.origin_prefix / "python"
        self.source = {"url": (self.root / "checkout").as_uri(), "dir_info": {"editable": True}}
        self.klygo = distribution("klygo", "2.1.2", source=self.source, requires=[
            "numpy>=1", "tomli; python_version < '3.11'", "py7zr>=1; extra == 'py7zr'",
            "cupy-cuda12x[ctk]>=14,<15; extra == 'cupy'", "torch; extra == 'torch'",
            "rarfile; extra == 'rarfile'",
        ], requires_python=">=3.10")
        self.base = distribution("numpy")
        self.origin_info = snapshot(self.origin, self.origin_prefix, [self.klygo, self.base, distribution("torch")])
        self.target_info = snapshot(self.python, self.prefix, [self.klygo, self.base])
        self.installs = []
        self.register()

        def inspect(exe, **kwargs):
            return deepcopy(self.origin_info if exe == self.origin else self.target_info)

        def install(argv, **kwargs):
            self.installs.append(argv)
            target = {item["name"]: item for item in self.target_info["packages"]}
            for name in ("numpy", "py7zr", "klygo"):
                if name == "klygo" and "--reinstall-package" not in argv:
                    continue
                packages = [item for item in self.origin_info["packages"] if item["name"] == name]
                if packages:
                    target[name] = packages[0]
            self.target_info["packages"] = list(target.values())
            return 0, []

        self.graph = Mock(return_value=(True, ""))
        for patcher in (
            patch.object(_core_sync, "query_interpreter", side_effect=inspect),
            patch.object(_core_sync, "require_tool", return_value="uv"),
            patch.object(_core_sync, "run_logged_command", side_effect=install),
            patch.object(_core_sync, "check_dependency_graph", self.graph),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def register(self, **overrides):
        self.registry.upsert("fixture", {
            "type": "venv", "state": "READY", "canonical_prefix": str(self.prefix),
            "python_executable": str(self.python), "ownership": False,
            "managed": True, "core_origin": str(self.origin), **overrides,
        })

    def get(self):
        return environments.get("fixture", root=self.root / "registry")

    def test_incremental_extra_upgrade_source_and_no_redundant_install(self):
        handle = self.get()
        self.assertEqual(self.installs, [])
        self.origin_info["packages"].append(distribution("py7zr"))
        handle.environ
        self.assertEqual(len(self.installs), 1)
        self.assertIn("py7zr>=1", self.installs[0])
        self.assertNotIn("torch", self.installs[0])
        self.assertNotIn("--reinstall-package", self.installs[0])

        self.origin_info["packages"][0] = distribution("klygo", "2.2", source=self.source, requires=self.klygo["requires"])
        self.get()
        self.assertEqual(len(self.installs), 2)
        self.assertIn("--reinstall-package", self.installs[1])
        self.assertIn(self.source["url"], self.installs[1])

        self.origin_info["packages"].pop()
        self.get()
        self.assertEqual(len(self.installs), 2)
        self.assertIn("py7zr", {item["name"] for item in self.target_info["packages"]})

    def test_extra_markers_follow_target_and_requires_python_is_checked(self):
        cupy = distribution("cupy-cuda12x", "14.1", requires=["cuda-runtime>=12; extra == 'ctk'"])
        self.origin_info["packages"].append(cupy)
        target = snapshot(self.python, self.prefix, [], version="3.10.19")
        before = _core_sync._core_requirements(self.klygo, self.origin_info, target)
        self.assertEqual(set(map(str, before)), {"numpy>=1", "tomli"})
        self.origin_info["packages"].append(distribution("cuda-runtime", "12"))
        after = _core_sync._core_requirements(self.klygo, self.origin_info, target)
        self.assertIn("cupy-cuda12x[ctk]<15,>=14", set(map(str, after)))
        with self.assertRaisesRegex(ValidationError, "requires Python"):
            _core_sync._core_requirements({**self.klygo, "requires_python": ">=3.12"}, self.origin_info, target)

    def test_external_registration_never_installs(self):
        self.register(managed=False, ownership=False)
        self.target_info["packages"] = []
        env = self.get()
        env.environ
        with env.lease():
            pass
        self.assertEqual(self.installs, [])
        self.assertEqual(self.registry.get_record("fixture")["state"], "READY")

    def test_concurrent_gets_install_once(self):
        self.origin_info["packages"].append(distribution("py7zr"))
        barrier = Barrier(4)

        def lookup():
            barrier.wait(timeout=5)
            return self.get().python

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = [executor.submit(lookup) for _ in range(4)]
            self.assertEqual([future.result(timeout=10) for future in results], [self.python] * 4)
        self.assertEqual(len(self.installs), 1)

    def test_conflict_is_dirty_and_active_leases_are_protected(self):
        self.origin_info["packages"].append(distribution("py7zr"))
        with patch.object(_core_sync, "active_leases", return_value=[{"pid": 1}]):
            with self.assertRaisesRegex(ValidationError, "active processes"):
                self.get()
        self.assertEqual(self.installs, [])
        self.assertEqual(self.registry.get_record("fixture")["state"], "READY")
        self.graph.return_value = False, "Backend requires a different dependency version"
        with self.assertRaisesRegex(ValidationError, "Core dependency conflict"):
            self.get()
        self.assertEqual(self.registry.get_record("fixture")["state"], "DIRTY")
        self.graph.return_value = True, ""
        self.get()
        self.assertEqual(self.registry.get_record("fixture")["state"], "READY")
        self.assertEqual(len(self.installs), 1)

    def test_managed_caller_uses_recorded_origin(self):
        with patch.object(sys, "prefix", str(self.prefix)):
            self.assertEqual(_core_sync.origin_python(self.registry), str(self.origin))

    def test_source_preserves_vcs_revision_and_subdirectory(self):
        package = distribution("klygo", source={
            "url": "https://example.invalid/klygo.git",
            "subdirectory": "python",
            "vcs_info": {"vcs": "git", "commit_id": "abc123"},
        })
        self.assertEqual(
            _core_sync._source_args(package), ["klygo @ git+https://example.invalid/klygo.git@abc123#subdirectory=python"],
        )


class TestEnvironmentProvisioning(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = files.path(temporary.name)

    def test_venv_and_conda_use_core_synchronization_before_ready(self):
        for mode in ("venv", "conda"):
            with self.subTest(mode=mode):
                setup = Mock()

                def synchronize(env, record, activation, **options):
                    self.assertEqual(record["state"], "INSTALLING")
                    self.assertTrue(record["managed"])
                    setup(env.name)
                    return record["core_origin"], snapshot(env.python, env.path, [])

                with (
                    patch.object(environments, "preflight_check"),
                    patch.object(environments, f"create_{mode}_prefix"),
                    patch.object(environments, "resolve_python_executable", return_value=Path(sys.executable)),
                    patch.object(environments, "install_packages") as install,
                    patch.object(environments, "synchronize", side_effect=synchronize),
                    patch("klygo.environments.conda.conda_activation_env", return_value={}),
                ):
                    env = getattr(environments, mode)(mode, dependencies=["backend-fixture"], root=self.root)
                install.assert_called_once()
                self.assertEqual(install.call_args.kwargs["packages"], ["backend-fixture"])
                setup.assert_called_once_with(mode)
                self.assertEqual(env._registry.get_record(mode)["state"], "READY")

    def test_system_post_install_runs_after_packages(self):
        for name in ("paddle", "detectron2", "mmdet"):
            with self.subTest(name=name):
                spec = environments.get_profile(name)
                env = Mock(path=self.root, python=files.path(sys.executable),
                           version=str(spec["python"]), environ={"PATH": "current"})
                env._lock_path.return_value = self.root / "system.lock"
                info = {"prefix": str(self.root), "base_prefix": str(self.root), "pep668": False}

                def post(**kwargs):
                    env.install.assert_called_once()
                    self.assertEqual(kwargs["steps"], spec["post_install"])
                    self.assertEqual(kwargs["python_exe"], env.python)
                    self.assertEqual(kwargs["env"], {"PATH": "current"})
                    self.assertTrue(kwargs["system"])

                with (
                    patch.object(environments, "current", return_value=env),
                    patch.object(environments, "query_interpreter", return_value=info),
                    patch.object(environments, "run_post_install", side_effect=post) as run_post,
                ):
                    with self.assertRaises(SecurityError):
                        environments.install(name, mode="system", root=self.root, verbose=False)
                    env.install.assert_not_called()
                    run_post.assert_not_called()
                    self.assertIs(environments.install(
                        name, mode="system", allow_system_mutation=True, root=self.root, verbose=False,
                    ), env)
                run_post.assert_called_once()

    def test_system_post_failure_never_logs_done(self):
        env = Mock(path=self.root, python=files.path(sys.executable), version="3.11.8", environ={})
        env._lock_path.return_value = self.root / "system.lock"
        info = {"prefix": str(self.root), "base_prefix": str(self.root), "pep668": False}
        profile = {"post_install": [["{python}", "-c", "pass"]]}
        with (
            patch.object(environments, "current", return_value=env),
            patch.object(environments, "get_profile", return_value=profile),
            patch.object(environments, "query_interpreter", return_value=info),
            patch.object(environments, "run_post_install", side_effect=ValidationError("Post-install failed")),
            patch.object(environments, "_LogSession") as log,
        ):
            with self.assertRaisesRegex(ValidationError, "Post-install failed"):
                environments.install("fixture", mode="system", allow_system_mutation=True, root=self.root)
        events = log.return_value.__enter__.return_value.event.call_args_list
        self.assertEqual([call.args[0] for call in events], ["INST", "POST"])


if __name__ == "__main__":
    unittest.main()

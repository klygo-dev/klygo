"""Regression tests for environment reuse drift detection, repair policy, and inference protection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from klygo import environments
from klygo.environments._registry import EnvironmentRegistry
from klygo.environments._security import EnvironmentError
from klygo.models._environment import _validate_profile_dependencies


class TestLifecyclePolicies(unittest.TestCase):
    """Verify reuse config-drift detection, in-place repair, and inference-only protection."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_reuse_detects_profile_dependency_drift_and_repair_fixes_in_place(self) -> None:
        profile_v1 = {"python": None, "python_locked": False, "dependencies": [], "post_install": []}
        profile_v2 = {"python": None, "python_locked": False, "dependencies": ["packaging"], "post_install": []}

        with patch("klygo.environments.get_profile", return_value=profile_v1), \
             patch("klygo.environments.list_profiles", return_value=["demo"]):
            env1 = environments.install("demo", mode="venv", backend="venv", root=self.root, verbose=False)
            self.assertTrue(env1.check()["ok"])

            # Place an unmanaged marker file inside prefix to confirm repair preserves unmanaged data
            marker = env1.path / "unmanaged_note.txt"
            marker.write_text("keep-me", encoding="utf-8")

            # Reusing with identical profile succeeds
            env_reused = environments.install("demo", mode="venv", backend="venv", policy="reuse", root=self.root, verbose=False)
            self.assertEqual(env_reused.path, env1.path)

        # Simulate profile dependency change -> reuse MUST detect drift instead of blindly reusing READY
        with patch("klygo.environments.get_profile", return_value=profile_v2), \
             patch("klygo.environments.list_profiles", return_value=["demo"]):
            with self.assertRaises(EnvironmentError) as ctx:
                environments.install("demo", mode="venv", backend="venv", policy="reuse", root=self.root, verbose=False)
            self.assertEqual(ctx.exception.code, "ENV_CONFIG_DRIFT")

            # policy="repair" repairs existing prefix in place and preserves unmanaged file
            with patch("klygo.environments.install_packages") as mock_install:
                env_repaired = environments.install(
                    "demo", mode="venv", backend="venv", policy="repair", root=self.root, verbose=False
                )
            mock_install.assert_called_once()
            self.assertEqual(env_repaired.path, env1.path)
            self.assertTrue(marker.is_file())
            self.assertEqual(marker.read_text(encoding="utf-8"), "keep-me")
            rec = EnvironmentRegistry(self.root).get_record("demo")
            self.assertEqual(rec["state"], "READY")
            self.assertEqual(rec["requirements"], ["packaging"])

            # Reuse now succeeds after repair aligned config_fingerprint
            env_after = environments.install("demo", mode="venv", backend="venv", policy="reuse", root=self.root, verbose=False)
            self.assertEqual(env_after.path, env1.path)

        # Cleanup owned environment cleanly
        removed = environments.remove("demo", root=self.root)
        self.assertTrue(
            any(item.get("name") == "demo" and item.get("action") == "removed" for item in removed.get("results", []))
        )
        self.assertFalse(environments.exists("demo", root=self.root))

    def test_torch_profile_inference_validation_allows_missing_pycocotools(self) -> None:
        env = environments.current(root=self.root)
        # Should NOT fail when torch + torchvision satisfy bounds without pycocotools
        _validate_profile_dependencies(
            "torch",
            env,
            python_version="3.11.15",
            versions={"torch": "2.7.1", "torchvision": "0.22.1"},
        )
        # Should still fail if torch itself is missing
        with self.assertRaisesRegex(RuntimeError, "missing 'torch"):
            _validate_profile_dependencies(
                "torch",
                env,
                python_version="3.11.15",
                versions={"torchvision": "0.22.1"},
            )


if __name__ == "__main__":
    unittest.main()

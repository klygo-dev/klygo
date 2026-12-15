"""Unit tests for klygo.utils checkpoint metadata, vocabulary, and locking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import importlib
import json
import multiprocessing
from pathlib import Path
import tempfile
import threading
import unittest

from klygo import files, utils
from klygo.utils import checkpoint_metadata, class_names
from klygo.utils.locking import file_lock, lock_path_for


def _spawn_lock_worker(resource: str, acquired, release) -> None:
    with file_lock(files.path(lock_path_for(resource))):
        acquired.set()
        if not release.wait(10):
            raise RuntimeError("Timed out waiting for lock release")


class TestCheckpointMetadata(unittest.TestCase):
    def test_no_sidecar_returns_empty_and_does_not_mutate_options(self):
        with tempfile.TemporaryDirectory() as root:
            weights = Path(root) / "model.pth"
            weights.write_bytes(b"weights")
            options = {"weights": str(weights)}
            snapshot = deepcopy(options)
            self.assertEqual(checkpoint_metadata(options), {})
            self.assertEqual(options, snapshot)

    def test_priority_order_and_override_conflicts(self):
        with tempfile.TemporaryDirectory() as root:
            weights = Path(root) / "model.pth"
            weights.write_bytes(b"weights")
            # 1. File sidecar (<weights>.json)
            Path(f"{weights}.json").write_text(
                json.dumps({"names": ["sidecar"], "model_config": {"a": 1}, "num_classes": 1}),
                encoding="utf-8",
            )
            # 2. Explicit metadata file
            explicit_file = Path(root) / "explicit.json"
            explicit_file.write_text(
                json.dumps({"names": ["explicit_file"], "preprocessing": {"img": 320}}),
                encoding="utf-8",
            )
            # 3. Checkpoint dict
            ckpt = {
                "names": ["ckpt"],
                "model_config": {"a": 2},
                "format_version": "2",
                "model_id": "custom/tiny",
                "ignored_key": 999,
            }

            # Sidecar only
            meta1 = checkpoint_metadata({"weights": str(weights)})
            self.assertEqual(meta1["names"], ["sidecar"])
            self.assertEqual(meta1["model_config"], {"a": 1})

            # Explicit file overrides sidecar
            meta2 = checkpoint_metadata({"weights": str(weights), "checkpoint_metadata": str(explicit_file)})
            self.assertEqual(meta2["names"], ["explicit_file"])
            self.assertEqual(meta2["preprocessing"], {"img": 320})

            # Explicit mapping overrides sidecar; checkpoint overrides explicit; options override checkpoint
            options = {
                "weights": str(weights),
                "checkpoint_metadata": {"names": ["explicit_map"], "num_classes": 5},
                "class_names": ["override_names"],
                "model_config": {"a": 3},
            }
            snapshot = deepcopy(options)
            meta3 = checkpoint_metadata(options, checkpoint=ckpt)
            self.assertEqual(meta3["names"], ["override_names"])
            self.assertEqual(meta3["model_config"], {"a": 3})
            self.assertEqual(meta3["num_classes"], 5)
            self.assertEqual(meta3["format_version"], "2")
            self.assertEqual(meta3["model_id"], "custom/tiny")
            self.assertNotIn("ignored_key", meta3)
            self.assertEqual(options, snapshot)

    def test_directory_sidecar_klygo_checkpoint_json(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir = Path(root) / "saved_model"
            model_dir.mkdir()
            (model_dir / "klygo-checkpoint.json").write_text(
                json.dumps({"names": {1: "person", 3: "car"}}),
                encoding="utf-8",
            )
            meta = checkpoint_metadata({"weights": str(model_dir)})
            self.assertEqual(meta["names"], {"1": "person", "3": "car"})


class TestClassNames(unittest.TestCase):
    def test_valid_sequences_mappings_and_non_contiguous_ids(self):
        self.assertEqual(class_names(["person", "car"]), {0: "person", 1: "car"})
        self.assertEqual(class_names(("dog",)), {0: "dog"})
        self.assertEqual(class_names({"1": "person", 5: "car"}), {1: "person", 5: "car"})

    def test_rejects_invalid_inputs_and_collisions(self):
        with self.assertRaises(ValueError):
            class_names(None)
        with self.assertRaises(TypeError):
            class_names("person")
        with self.assertRaises(TypeError):
            class_names(b"person")
        for bad in ([], {}, {0: "a", "0": "b"}, {True: "a"}, {-1: "a"}, {0: ""}, {0: "   "}, {0: 123}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                class_names(bad)


class TestLockPathAndLocking(unittest.TestCase):
    def test_lock_path_for_file_dir_relative_and_absolute(self):
        with tempfile.TemporaryDirectory() as root:
            f = Path(root) / "weights.bin"
            d = Path(root) / "saved_model"
            d.mkdir()
            self.assertEqual(lock_path_for(f), str(f.resolve().parent / ".weights.bin.lock"))
            self.assertEqual(lock_path_for(d), str(d.resolve().parent / ".saved_model.lock"))
            self.assertEqual(lock_path_for(str(f)), lock_path_for(f))
            rel = Path("some_rel_artifact")
            self.assertEqual(lock_path_for(rel), str(rel.resolve().parent / ".some_rel_artifact.lock"))

    def test_file_lock_thread_serialization_exception_release_and_timeout(self):
        with tempfile.TemporaryDirectory() as root:
            resource = Path(root) / "target"
            other = Path(root) / "other"
            entered = threading.Event()
            release = threading.Event()
            waiting = threading.Event()

            def holder():
                with self.assertRaises(RuntimeError), file_lock(files.path(lock_path_for(resource))):
                    entered.set()
                    self.assertTrue(release.wait(5))
                    raise RuntimeError("boom")

            def waiter():
                waiting.set()
                with file_lock(files.path(lock_path_for(resource))):
                    return True

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut1 = pool.submit(holder)
                self.assertTrue(entered.wait(5))
                # Timeout while locked by another thread
                with self.assertRaises(TimeoutError):
                    with file_lock(files.path(lock_path_for(resource)), timeout=0.1):
                        pass
                # Different resource does not block
                with file_lock(files.path(lock_path_for(other)), timeout=1.0):
                    pass
                fut2 = pool.submit(waiter)
                self.assertTrue(waiting.wait(5))
                self.assertFalse(fut2.done())
                release.set()
                fut1.result(timeout=5)
                self.assertTrue(fut2.result(timeout=5))

    def test_file_lock_process_serialization(self):
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as root:
            resource = str(Path(root) / "shared_cache")
            acquired, release = ctx.Event(), ctx.Event()
            proc = ctx.Process(target=_spawn_lock_worker, args=(resource, acquired, release))
            try:
                with file_lock(files.path(lock_path_for(resource))):
                    proc.start()
                    self.assertFalse(acquired.wait(0.4))
                self.assertTrue(acquired.wait(15))
                release.set()
                proc.join(15)
                self.assertEqual(proc.exitcode, 0)
            finally:
                release.set()
                if proc.is_alive():
                    proc.terminate()
                    proc.join(5)

    def test_packaging_and_removed_modules(self):
        self.assertIs(utils.checkpoint_metadata, checkpoint_metadata)
        self.assertIs(utils.class_names, class_names)
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("klygo.models._cache")
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("klygo.models.detection._checkpoint")


if __name__ == "__main__":
    unittest.main()

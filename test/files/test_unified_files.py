"""Tests for the Unified Files API (100 public APIs, 10 formats, 5 download providers)."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from klygo import environments, files


class TestUnifiedFilesAPI(unittest.TestCase):
    def test_public_api_inventory_count_and_formats(self):
        self.assertEqual(len(files.__all__), 100)
        for sym in files.__all__:
            self.assertTrue(hasattr(files, sym), msg=f"Missing export: {sym}")

        inv = files.formats()
        self.assertEqual(len(inv), 10)
        for fmt in ("json", "jsonl", "yaml", "toml", "csv", "text", "ini", "env", "xml", "pickle"):
            self.assertIn(fmt, inv)

        self.assertTrue(files.supports("json", "loads"))
        self.assertTrue(files.supports(".yml", "iter_load"))
        self.assertTrue(files.supports("jsonl", "append"))
        self.assertFalse(files.supports("pickle", "validate"))
        self.assertFalse(files.supports("unknown-fmt"))

    def test_structured_io_roundtrip_memory_streaming_append_and_validate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # JSON & JSONL
            payload = files.dumps({"a": 1, "b": "x"}, format="json", indent=None, sort_keys=True)
            self.assertEqual(files.loads(payload, format="json"), {"a": 1, "b": "x"})
            self.assertTrue(files.validates(payload, format="json"))
            self.assertEqual("".join(files.iter_dumps({"k": 1}, format="json")), '{"k": 1}')

            jsonl_path = root / "records.jsonl"
            files.iter_save(jsonl_path, ({"id": i} for i in range(3)), overwrite=True)
            files.append(jsonl_path, {"id": 3})
            self.assertEqual(list(files.iter_load(jsonl_path)), [{"id": 0}, {"id": 1}, {"id": 2}, {"id": 3}])
            self.assertTrue(files.validate(jsonl_path))

            # YAML documents & converts
            yaml_text = files.converts('{"name":"klygo","v":2}', "json", "yaml")
            self.assertIn("name: klygo", yaml_text)
            yaml_docs = root / "docs.yaml"
            files.iter_save(yaml_docs, [{"a": 1}, {"b": 2}], overwrite=True)
            files.append(yaml_docs, {"c": 3})
            self.assertEqual(list(files.iter_load(yaml_docs)), [{"a": 1}, {"b": 2}, {"c": 3}])

            # TOML native comment preservation
            toml_path = root / "cfg.toml"
            toml_path.write_text("# header comment\n[project]\nversion = \"2.1.2\"\n", encoding="utf-8")
            doc = files.load(toml_path, native=True, verbose=False)
            doc["project"]["version"] = "2.2.0"
            files.save(toml_path, doc, overwrite=True, verbose=False)
            self.assertIn("# header comment", toml_path.read_text(encoding="utf-8"))
            self.assertEqual(files.load(toml_path, verbose=False)["project"]["version"], "2.2.0")

            # CSV generator stream & append
            csv_path = root / "bench.csv"
            files.iter_save(
                csv_path,
                ({"model": f"m{i}", "fps": str(i * 10)} for i in range(2)),
                fieldnames=["model", "fps"],
                overwrite=True,
            )
            files.append(csv_path, {"model": "m2", "fps": "20"})
            self.assertEqual(len(list(files.iter_load(csv_path))), 3)

            # ENV parser (quotes, comments, export, interpolation, multiline)
            env_text = (
                "export FOO=bar # inline comment\n"
                "GREET=\"hello\\nworld\"\n"
                "REF=\"${FOO}_baz\"\n"
                "EMPTY=\n"
            )
            parsed_env = files.loads(env_text, format="env", interpolate=True)
            self.assertEqual(parsed_env["FOO"], "bar")
            self.assertEqual(parsed_env["GREET"], "hello\nworld")
            self.assertEqual(parsed_env["REF"], "bar_baz")
            self.assertEqual(parsed_env["EMPTY"], "")

            # XML safe check & iter_load
            xml_text = "<root><item id='1'>one</item><item id='2'>two</item></root>"
            self.assertEqual(len(list(files.iter_loads(xml_text, format="xml", tag="item"))), 2)
            with self.assertRaises(ValueError):
                files.validates("<!DOCTYPE foo><root/>", format="xml")

            # Pickle binary bytes
            raw_pkl = files.dumps({"x": [1, 2]}, format="pickle")
            self.assertIsInstance(raw_pkl, bytes)
            self.assertEqual(files.loads(raw_pkl, format="pickle"), {"x": [1, 2]})

    def test_filesystem_paths_metadata_and_streams(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            f1 = root / "a" / "hello.txt"
            files.touch(f1)
            self.assertTrue(files.is_empty(f1))
            files.write_bytes(f1, b"abc", overwrite=True)
            files.append_bytes(f1, b"def")
            self.assertEqual(files.read_bytes(f1), b"abcdef")
            self.assertFalse(files.is_empty(f1))

            # Sync directories
            dst = root / "b"
            stats = files.sync(root / "a", dst)
            self.assertEqual(stats["copied"], 1)
            self.assertTrue((dst / "hello.txt").is_file())
            files.clear(dst)
            self.assertTrue(files.is_empty(dst))

            # Paths
            self.assertTrue(files.is_reserved("COM1.txt", platform="windows"))
            if sys.platform.startswith("win"):
                self.assertTrue(files.is_reserved("COM1.txt"))
            self.assertFalse(files.is_reserved("normal.txt"))
            uri = files.as_uri(f1)
            self.assertEqual(files.from_uri(uri).resolve(), f1.resolve())
            self.assertTrue(files.is_relative("rel/path"))

            # Metadata & hashes
            self.assertTrue(files.verify_hash(f1, files.hash(f1, "sha256"), "sha256"))
            shake = files.hash(f1, "shake_128", length=16)
            self.assertEqual(len(shake), 32)
            self.assertIn("free", files.disk_usage(root))
            self.assertEqual(files.mime_type("photo.png"), "image/png")

            # Temporary & streams
            with files.temp_dir(dir=root) as td:
                self.assertTrue(Path(td).is_dir())
            ms = files.memory_stream("hi")
            self.assertEqual(ms.read(), "hi")
            with files.open(root / "opened.txt", "w") as s:
                s.write("ok")
            self.assertEqual((root / "opened.txt").read_text(encoding="utf-8"), "ok")

    def test_http_cache_hit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_dir = root / "cache"
            call_count = 0

            class _Resp(io.BytesIO):
                headers = {"content-length": "5"}
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            def fake_urlopen(req, **kwargs):
                nonlocal call_count
                call_count += 1
                return _Resp(b"hello")

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                files.download("https://example.test/data.bin", destination=root / "d1", cache=True, cache_dir=cache_dir, verbose=False)
                files.download("https://example.test/data.bin", destination=root / "d2", cache=True, cache_dir=cache_dir, verbose=False)
            self.assertEqual(call_count, 1)
            self.assertEqual((root / "d2" / "data.bin").read_bytes(), b"hello")

    def test_io_edge_cases_and_filesystem_extras(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)

            # INI preserve_case & native
            ini_text = "[Section]\nCamelKey = Val\n"
            parser = files.loads(ini_text, format="ini", native=True, preserve_case=True)
            self.assertEqual(parser["Section"]["CamelKey"], "Val")

            # CSV append schema mismatch
            csv_p = root / "t.csv"
            files.save(csv_p, [{"a": "1", "b": "2"}], verbose=False)
            with self.assertRaises(ValueError):
                files.append(csv_p, [{"a": "3", "b": "4"}], fieldnames=["x", "y"])

            # JSONL on_error="skip"
            bad_jsonl = '{"a": 1}\n{bad json\n{"a": 2}\n'
            self.assertEqual(list(files.iter_loads(bad_jsonl, format="jsonl", on_error="skip")), [{"a": 1}, {"a": 2}])

            # ENV duplicate_policy
            with self.assertRaises(ValueError):
                files.loads("A=1\nA=2\n", format="env", duplicate_policy="error")
            self.assertEqual(files.loads("A=1\nA=2\n", format="env", duplicate_policy="first")["A"], "1")

            # Filesystem: truncate, replace, sync(delete=True), hardlink, stat, permissions, spooled, temp_file
            f1 = root / "f1.bin"
            files.write_bytes(f1, b"0123456789")
            files.truncate(f1, 4)
            self.assertEqual(files.read_bytes(f1), b"0123")

            hl = root / "f1_hard.bin"
            files.hardlink(f1, hl)
            self.assertTrue(files.same_file(f1, hl))
            self.assertTrue(files.is_readable(f1))
            self.assertTrue(files.is_writable(f1))
            self.assertIsNotNone(files.permissions(f1))

            sync_src = root / "s_src"
            sync_dst = root / "s_dst"
            sync_src.mkdir()
            sync_dst.mkdir()
            (sync_src / "keep.txt").write_text("k", encoding="utf-8")
            (sync_dst / "extra.txt").write_text("e", encoding="utf-8")
            res = files.sync(sync_src, sync_dst, delete=True)
            self.assertEqual(res["deleted"], 1)
            self.assertFalse((sync_dst / "extra.txt").exists())

            sp = files.spooled_file(max_size=128)
            sp.write(b"buf")
            sp.seek(0)
            self.assertEqual(sp.read(), b"buf")
            sp.close()

            tp = files.temp_path(suffix=".txt", dir=root)
            self.assertTrue(tp.exists())
            tp.unlink()

            # Path helpers
            self.assertTrue(files.match("a/b/cat.jpg", "*.jpg"))
            self.assertIn("cat.jpg", files.parts("a/b/cat.jpg"))

    def test_offline_multi_environment_jsonl_exchange(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            shared = Path(tmpdir) / "shared.jsonl"
            env = environments.current()
            writer_code = (
                "from klygo import files; "
                f"files.append({str(shared)!r}, {{'model_id': 'm1', 'score': 0.9}})"
            )
            proc = subprocess.run(
                [str(env.python), "-c", writer_code],
                env=env.environ,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            records = list(files.iter_load(shared))
            self.assertEqual(records, [{"model_id": "m1", "score": 0.9}])

    def test_download_cache_integrity_and_corrupt_recovery(self):
        payload = b"verified-model-weights-v1"
        digest = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cache_dir = root / "cache"
            call_count = 0
            serve_bytes = payload

            class _Resp(io.BytesIO):
                status = 200

                def __init__(self, data: bytes):
                    super().__init__(data)
                    self.headers = {"content-length": str(len(data))}

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    self.close()

            def fake_urlopen(req, **kwargs):
                nonlocal call_count
                call_count += 1
                return _Resp(serve_bytes)

            with self.assertRaises(ValueError):
                files.download(
                    "https://example.test/weights.bin",
                    destination=root / "bad_size",
                    expected_size=-1,
                    verbose=False,
                )
            with self.assertRaises(ValueError):
                files.download(
                    "https://example.test/weights.bin",
                    destination=root / "bad_alg",
                    checksum=digest,
                    algorithm="not_a_real_hash_alg",
                    verbose=False,
                )

            with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen):
                out1 = files.download(
                    "https://example.test/weights.bin",
                    destination=root / "d1",
                    cache=True,
                    cache_dir=cache_dir,
                    checksum=digest,
                    expected_size=len(payload),
                    return_path=True,
                    verbose=False,
                )
                self.assertEqual(out1.read_bytes(), payload)
                self.assertEqual(call_count, 1)

                with self.assertRaises(FileExistsError):
                    files.download(
                        "https://example.test/weights.bin", root / "d1",
                        cache=True, cache_dir=cache_dir, verbose=False,
                    )
                reused = files.download(
                    "https://example.test/weights.bin", root / "d1",
                    cache=True, cache_dir=cache_dir, checksum=digest, return_path=True, verbose=False,
                )
                self.assertEqual(reused, out1)
                self.assertEqual(call_count, 1)

                # Cache hit with matching integrity
                out2 = files.download(
                    "https://example.test/weights.bin",
                    destination=root / "d2",
                    cache=True,
                    cache_dir=cache_dir,
                    checksum=digest,
                    expected_size=len(payload),
                    return_path=True,
                    verbose=False,
                )
                self.assertEqual(out2.read_bytes(), payload)
                self.assertEqual(call_count, 1)

                # Corrupt cache entry -> treated as miss, unlinked, and re-downloaded
                cached_files = [
                    p for p in cache_dir.rglob("weights.bin") if p.is_file()
                ]
                self.assertEqual(len(cached_files), 1)
                cached_files[0].write_bytes(b"corrupt-cache-bytes!!!!!!")

                out3 = files.download(
                    "https://example.test/weights.bin",
                    destination=root / "d3",
                    cache=True,
                    cache_dir=cache_dir,
                    checksum=digest,
                    expected_size=len(payload),
                    return_path=True,
                    verbose=False,
                )
                self.assertEqual(out3.read_bytes(), payload)
                self.assertEqual(call_count, 2)
                self.assertEqual(cached_files[0].read_bytes(), payload)

                # Existing destination with bad bytes and overwrite=False must not succeed
                bad_dest = root / "d4"
                bad_dest.mkdir(parents=True, exist_ok=True)
                (bad_dest / "weights.bin").write_bytes(b"stale-bad-bytes")
                with self.assertRaises((OSError, ValueError)):
                    files.download(
                        "https://example.test/weights.bin",
                        destination=bad_dest,
                        cache=True,
                        cache_dir=cache_dir,
                        checksum=digest,
                        expected_size=len(payload),
                        overwrite=False,
                        verbose=False,
                    )

                # Failed fresh download must not populate cache
                serve_bytes = b"wrong-payload"
                with self.assertRaises((OSError, ValueError)):
                    files.download(
                        "https://example.test/fresh_fail.bin",
                        destination=root / "d5",
                        cache=True,
                        cache_dir=cache_dir,
                        checksum=digest,
                        verbose=False,
                    )
                self.assertEqual(list(cache_dir.rglob("fresh_fail.bin")), [])

    def test_download_cache_bypasses_authenticated_requests(self):
        cases = [
            ("https://example.test/model.bin", {"Authorization": "Bearer private"}),
            ("https://user:private@example.test/model.bin", None),
            ("https://example.test/model.bin?X-Amz-Signature=private", None),
            ("https://example.test/model.bin?sv=1&sig=private", None),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "cache"
            for index, (url, headers) in enumerate(cases):
                with self.subTest(index=index):
                    responses = [io.BytesIO(b"a"), io.BytesIO(b"b")]
                    for response in responses:
                        response.headers = {"content-length": "1"}
                    with mock.patch("urllib.request.urlopen", side_effect=responses) as opener:
                        for attempt in range(2):
                            target = files.download(
                                url, root / f"{index}-{attempt}", headers=headers,
                                cache=True, cache_dir=cache, return_path=True, verbose=False,
                            )
                            self.assertEqual(target.read_bytes(), bytes([97 + attempt]))
                    self.assertEqual(opener.call_count, 2)
            self.assertFalse(cache.exists())

    def test_concurrent_cache_miss_downloads_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            barrier = threading.Barrier(4)

            def open_response(*args, **kwargs):
                response = io.BytesIO(b"shared")
                response.headers = {"content-length": "6"}
                time.sleep(0.05)
                return response

            def worker(index):
                barrier.wait(timeout=5)
                result = files.download(
                    "https://example.test/shared.bin", root / f"dest-{index}",
                    cache=True, cache_dir=root / "cache", return_path=True, verbose=False,
                )
                return result.read_bytes()

            with mock.patch("urllib.request.urlopen", side_effect=open_response) as opener:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    self.assertEqual(list(pool.map(worker, range(4))), [b"shared"] * 4)
            self.assertEqual(opener.call_count, 1)
            self.assertEqual(list((root / "cache").rglob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()

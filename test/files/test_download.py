"""Behavioral contract for direct HTTP, HTTPS and FTP downloads."""

import ftplib
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

from klygo import files


URL = "https://example.test/data.bin"


class Response(io.BytesIO):
    def __init__(self, data, *, status=200, url=None, **headers):
        super().__init__(data)
        self.status = status
        self.url = url
        self.headers = headers

    def geturl(self):
        return self.url


class TestDownload(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.target = self.root / "data.bin"

    def test_https_filename_and_http_headers(self):
        class Destination:
            def __fspath__(self):
                return str(self_root / "out.bin")

        self_root = self.root
        with patch("urllib.request.urlopen", return_value=Response(
            b"remote", url="https://cdn.example.test/unknown",
            **{"Content-Disposition": "attachment; filename=report.csv; filename*=UTF-8''report%20data.csv"},
        )) as opener:
            result = files.download(
                URL, Destination(), headers={"X-Trace": "ok"}, timeout=3, verbose=False, return_path=True,
            )
        self.assertEqual(result, self.root / "out.bin" / "report data.csv")
        self.assertEqual(result.read_bytes(), b"remote")
        self.assertEqual(opener.call_args.args[0].get_header("X-trace"), "ok")
        self.assertEqual(opener.call_args.kwargs["timeout"], 3)

    def test_direct_urls_and_removed_options(self):
        for source in ("data.bin", "file:///data.bin", "hf://org/repo/file.bin"):
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, "direct"):
                files.download(source, self.root, verbose=False)
        with self.assertRaises(TypeError):
            files.download(self.target, self.root)
        for name in (
            "output_dir", "backend", "mode", "recursive", "extract",
            "keep_archive", "workers", "auth", "expected_sha256",
        ):
            with self.subTest(name=name), self.assertRaises(TypeError):
                files.download(URL, **{name: None})
        for options in ({"expected_size": -1}, {"timeout": 0}, {"retries": -1}, {"chunk_size": True},
                        {"checksum": "invalid"}, {"algorithm": "bad-hash"}, {"headers": {"X": "a\nb"}}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                files.download(URL, self.root, **options)

    def test_overwrite_and_return_path(self):
        responses = [Response(b"remote"), Response(b"other"), Response(b"other")]
        with patch("urllib.request.urlopen", side_effect=responses):
            self.assertIsNone(files.download(URL, self.root, verbose=False))
            with self.assertRaises(FileExistsError):
                files.download(URL, self.root, verbose=False)
            self.assertEqual(self.target.read_bytes(), b"remote")
            self.assertEqual(
                files.download(URL, self.root, overwrite=True, verbose=False, return_path=True), self.target,
            )
        self.assertEqual(self.target.read_bytes(), b"other")

    def test_integrity_failures_preserve_existing_file_and_clean_stage(self):
        self.target.write_bytes(b"original")
        for headers, options, error in (
            ({"content-length": "10"}, {}, OSError),
            ({"content-length": "5"}, {"expected_size": 6}, OSError),
            ({}, {"checksum": "0" * 64}, ValueError),
        ):
            with self.subTest(options=options):
                with patch("urllib.request.urlopen", return_value=Response(b"short", **headers)):
                    with self.assertRaises(error):
                        files.download(URL, self.root, overwrite=True, verbose=False, **options)
                self.assertEqual(self.target.read_bytes(), b"original")
                self.assertEqual(list(self.root.iterdir()), [self.target])

    def test_http_resume_validated_by_etag_and_content_range(self):
        responses = [
            Response(b"abc", etag='"v1"', **{"content-length": "6"}),
            Response(b"def", status=206, etag='"v1"', **{"content-range": "bytes 3-5/6"}),
        ]
        with patch("urllib.request.urlopen", side_effect=responses) as opener, patch("time.sleep"):
            files.download(URL, self.root, retries=1, verbose=False)
        request = opener.call_args.args[0]
        self.assertEqual(request.get_header("Range"), "bytes=3-")
        self.assertEqual(request.get_header("If-range"), '"v1"')
        self.assertEqual(self.target.read_bytes(), b"abcdef")

    def test_http_resume_restarts_when_range_ignored_invalid_or_stale(self):
        for second in ("ignored", "changed", "invalid", "unsatisfiable"):
            with self.subTest(second=second):
                complete = Response(b"NEW123", etag='"v2"', **{"content-length": "6"})
                responses = [Response(b"abc", etag='"v1"', **{"content-length": "6"})]
                if second == "ignored":
                    responses.append(complete)
                elif second == "unsatisfiable":
                    responses.extend([HTTPError(URL, 416, "Range not satisfiable", {}, None), complete])
                else:
                    responses.extend([Response(
                        b"123", status=206, etag='"v2"' if second == "changed" else '"v1"',
                        **{"content-range": "bytes 3-5/6" if second == "changed" else "bytes 2-4/6"},
                    ), complete])
                with patch("urllib.request.urlopen", side_effect=responses) as opener, patch("time.sleep"):
                    files.download(URL, self.root, retries=1, overwrite=True, verbose=False)
                if second != "ignored":
                    self.assertIsNone(opener.call_args.args[0].get_header("Range"))
                self.assertEqual(self.target.read_bytes(), b"NEW123")

    def test_retry_timeout_and_checksum_without_etag(self):
        digest = hashlib.sha256(b"abcdef").hexdigest()
        responses = [TimeoutError("Private URL with credentials"),
                     Response(b"abc", **{"content-length": "6"}),
                     Response(b"def", status=206, **{"content-range": "bytes 3-5/6"})]
        with patch("urllib.request.urlopen", side_effect=responses) as opener, patch("time.sleep"):
            files.download(URL, self.root, retries=2, checksum=digest, verbose=False)
        self.assertEqual(opener.call_args.args[0].get_header("Range"), "bytes=3-")
        self.assertEqual(self.target.read_bytes(), b"abcdef")
        with patch("urllib.request.urlopen", side_effect=TimeoutError("private-token")):
            with self.assertRaisesRegex(OSError, r"Download failed \(TimeoutError\)") as error:
                files.download(URL, self.root, verbose=False)
        self.assertNotIn("private-token", str(error.exception))

    def test_ftp_resumes_or_restarts_when_rest_is_unavailable(self):
        for accepts_rest in (True, False):
            with self.subTest(accepts_rest=accepts_rest):
                client = MagicMock()
                client.__enter__.return_value = client
                client.size.return_value = 6
                client.sendcmd.return_value = "213 20261123120000"
                attempts = []

                def retrieve(command, write, blocksize, rest=None):
                    attempts.append(rest)
                    if len(attempts) == 1:
                        write(b"abc")
                        raise ConnectionResetError()
                    if rest and not accepts_rest:
                        raise ftplib.error_perm("502 REST not implemented")
                    write(b"def" if rest else b"abcdef")

                client.retrbinary.side_effect = retrieve
                with patch("ftplib.FTP", return_value=client), patch("time.sleep"):
                    path = files.download(
                        "ftp://example.test/files/data.bin", self.root, retries=1, verbose=False,
                        overwrite=True, expected_size=6, return_path=True,
                    )
                self.assertEqual(path.read_bytes(), b"abcdef")
                self.assertEqual(attempts, [None, 3] if accepts_rest else [None, 3, None])
                client.connect.assert_called_with("example.test", 21)


if __name__ == "__main__":
    unittest.main()

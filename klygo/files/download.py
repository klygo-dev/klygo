"""Direct URL downloads with atomic publication and a verified cache."""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Mapping
from urllib.parse import parse_qsl, urlsplit

from klygo.utils.locking import file_lock
from klygo.utils.progress import ProgressBar
from klygo.validators import validate_type

from ._atomic import atomic_write_path
from ._download._integrity import verify_downloaded_file
from ._download._transfer import safe_filename, stream_url_to_file
from ._typing import PathInput
from .filesystem import mkdir
from .io import load, save
from .metadata import hash as file_hash
from .paths import path as to_path

__all__ = ["download"]

_SENSITIVE_QUERY = {
    "access_token", "api_key", "auth", "authorization", "awsaccesskeyid",
    "credential", "expires", "googleaccessid", "key", "password", "policy",
    "sas", "se", "sig", "signature", "sp", "sv", "token",
}


def _cache_entry(parsed, headers, cache_dir):
    keys = {key.lower() for key, _ in parse_qsl(parsed.query, keep_blank_values=True)}
    if headers or parsed.username is not None or parsed.password is not None or keys & _SENSITIVE_QUERY:
        return None
    if any(key.startswith(("x-amz-", "x-goog-")) or "token" in key for key in keys):
        return None
    root = to_path(cache_dir) if cache_dir is not None else Path.home() / ".klygo/resources/downloads/http"
    key = hashlib.sha256(parsed._replace(fragment="").geturl().encode("utf-8")).hexdigest()
    return root / key


def _cache_hit(entry, integrity):
    try:
        metadata = load(entry / "metadata.json", verbose=False)
        name = safe_filename(metadata["name"])
        if name is None or name != metadata["name"]:
            return None
        cached = entry / "files" / name
        verify_downloaded_file(cached, checksum=metadata["sha256"], expected_size=metadata["size"])
        if integrity["checksum"] is not None or integrity["expected_size"] is not None:
            verify_downloaded_file(cached, **integrity)
    except (OSError, KeyError, TypeError, ValueError):
        return None
    return cached


def _publish(source, target, overwrite, *, staged=False):
    if staged:
        if overwrite:
            os.replace(source, target)
        else:
            os.link(source, target)
    else:
        with atomic_write_path(target, overwrite=overwrite) as temporary:
            shutil.copyfile(source, temporary)


def download(
    source: str,
    destination: PathInput | None = None,
    overwrite: bool = False,
    verbose: bool = True,
    *,
    resume: bool = True,
    timeout: float = 60.0,
    retries: int = 0,
    chunk_size: int = 1024 * 1024,
    headers: Mapping[str, str] | None = None,
    checksum: str | None = None,
    algorithm: str = "sha256",
    expected_size: int | None = None,
    cache: bool = False,
    cache_dir: PathInput | None = None,
    return_path: bool = False,
) -> Path | None:
    """Download a file from a direct HTTP, HTTPS, or FTP URL.

    Parameters
    ----------
    source : str
        Direct URL of the file.
    destination : path-like, optional
        Directory for the downloaded file. Defaults to the current directory.
    overwrite : bool, default=False
        Allow replacement of an existing file after verification.
    verbose : bool, default=True
        Show transfer progress.
    resume : bool, default=True
        Reuse partial bytes on retry when the server and resource support it.
    timeout : float, default=60.0
        Socket timeout in seconds.
    retries : int, default=0
        Number of additional attempts after a transfer fails.
    chunk_size : int, default=1048576
        Maximum bytes read per chunk.
    headers : mapping of str to str, optional
        HTTP request headers.
    checksum : str, optional
        Expected hexadecimal digest.
    algorithm : str, default='sha256'
        Digest algorithm for checksum.
    expected_size : int, optional
        Expected complete file length in bytes.
    cache : bool, default=False
        Share verified downloads across calls. Authenticated requests bypass it.
    cache_dir : path-like, optional
        Root directory for cached files.
    return_path : bool, default=False
        Return the published file path.

    Returns
    -------
    pathlib.Path or None
        Published file path when requested.

    Raises
    ------
    TypeError
        An argument has an invalid type.
    ValueError
        A URL, option, or checksum is invalid.
    FileExistsError
        An existing target cannot be replaced. A cache hit may reuse an
        existing target when it passes the caller's integrity checks.
    OSError
        Transport or size verification failed.
    """
    validate_type(source, str, "source")
    for name, value in (
        ("overwrite", overwrite), ("verbose", verbose), ("resume", resume),
        ("cache", cache), ("return_path", return_path),
    ):
        validate_type(value, bool, name)
    for name, value in (("destination", destination), ("cache_dir", cache_dir)):
        if value is not None:
            validate_type(value, (str, os.PathLike), name)

    try:
        parsed = urlsplit(source)
        _ = parsed.port
    except ValueError:
        raise ValueError("Invalid download URL") from None
    if parsed.scheme not in {"http", "https", "ftp"} or not parsed.hostname:
        raise ValueError("source must be a direct HTTP, HTTPS, or FTP URL")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive number of seconds")
    for name, value, minimum in (("retries", retries, 0), ("chunk_size", chunk_size, 1),
                                ("expected_size", expected_size, 0)):
        if name == "expected_size" and value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if headers is not None:
        validate_type(headers, Mapping, "headers")
        for name, value in headers.items():
            validate_type(name, str, "header name")
            validate_type(value, str, "header value")
            if (not re.fullmatch(r"[!#$%&'*+.\-^_`|~0-9A-Za-z]+", name)
                    or any(char in value for char in "\r\n\0")):
                raise ValueError("Invalid HTTP header")
            if name.lower() in {"range", "if-range", "proxy-authorization"}:
                raise ValueError("Range, If-Range, and Proxy-Authorization cannot be supplied as request headers")
            try:
                value.encode("latin-1")
            except UnicodeError:
                raise ValueError("Invalid HTTP header encoding") from None
        if headers and parsed.scheme == "ftp":
            raise ValueError("headers are only supported for HTTP and HTTPS")
    validate_type(algorithm, str, "algorithm")
    try:
        digest_size = hashlib.new(algorithm).digest_size
    except ValueError:
        raise ValueError("Unsupported checksum algorithm") from None
    if checksum is not None:
        validate_type(checksum, str, "checksum")
        checksum = checksum.strip().lower()
        if not digest_size or not re.fullmatch(rf"[0-9a-f]{{{2 * digest_size}}}", checksum):
            raise ValueError(f"checksum must be a {2 * digest_size}-character hexadecimal digest")

    target_dir = to_path(destination if destination is not None else ".")
    mkdir(target_dir)
    integrity = dict(checksum=checksum, algorithm=algorithm, expected_size=expected_size)
    entry = _cache_entry(parsed, headers, cache_dir) if cache else None
    lock = file_lock(entry / ".cache.lock", timeout=max(600, timeout * (retries + 1))) if entry else nullcontext()

    with lock, ProgressBar(total=1, desc="Downloading", unit="file", verbose=verbose, colour="cyan") as bar:
        cached = _cache_hit(entry, integrity) if entry is not None else None
        if cached is not None:
            target = target_dir / cached.name
            if not overwrite and target.exists() and (checksum is not None or expected_size is not None):
                verify_downloaded_file(target, **integrity)
            else:
                _publish(cached, target, overwrite)
        else:
            with TemporaryDirectory(prefix=".klygo-download-", dir=target_dir) as staging:
                contents = to_path(staging) / "payload"
                name = stream_url_to_file(
                    source, contents, headers=headers, timeout=float(timeout),
                    retries=retries, chunk_size=chunk_size, resume=resume, **integrity,
                )
                target = target_dir / name
                if entry is not None:
                    cached = entry / "files" / name
                    _publish(contents, cached, True)
                    save(entry / "metadata.json", {
                        "name": name, "size": contents.stat().st_size, "sha256": file_hash(contents),
                    }, overwrite=True, verbose=False)
                _publish(contents, target, overwrite, staged=True)
        bar.update(1)
    return target if return_path else None

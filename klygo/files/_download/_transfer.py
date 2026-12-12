"""Direct HTTP and FTP transfers into caller-owned staging files."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from email.message import Message
from email.utils import collapse_rfc2231_value
import ftplib
import http.client
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib import request as urllib_request

from ._integrity import verify_downloaded_file


def safe_filename(name):
    """Use a portable basename from a remote response."""
    if not isinstance(name, str):
        return None
    name = name.replace("\\", "/").rsplit("/", 1)[-1].strip().rstrip(". ")
    if not name or re.search(r'[<>:"|?*\x00-\x1f\x7f]', name):
        return None
    if re.fullmatch(r"(?i)(?:CON|PRN|AUX|NUL|COM[0-9\u00b9\u00b2\u00b3]|LPT[0-9\u00b9\u00b2\u00b3])(?:\..*)?", name):
        return None
    return name


def _header(headers, key):
    return next((value for name, value in headers.items() if name.lower() == key), None)


def _filename(url, response=None):
    if response is not None:
        disposition = _header(response.headers, "content-disposition")
        if disposition:
            message = Message()
            message["Content-Disposition"] = disposition
            extended = next((
                value for key, value in message.get_params(header="content-disposition", failobj=[])
                if key.lower() == "filename" and isinstance(value, tuple)
            ), None)
            filename = collapse_rfc2231_value(extended) if extended else message.get_filename()
            if name := safe_filename(filename):
                return name
        final_url = getattr(response, "geturl", lambda: None)()
    else:
        final_url = None
    for candidate in (final_url, url):
        if candidate and (name := safe_filename(unquote(urlsplit(candidate).path.rsplit("/", 1)[-1]))):
            if name.lower() not in {"view", "edit", "preview", "open", "uc", "download"}:
                return name
    return "downloaded_file"


def _length(headers):
    value = _header(headers, "content-length")
    return int(value) if value is not None and re.fullmatch(r"[0-9]+", str(value).strip()) else None


def _strong_etag(headers):
    value = _header(headers, "etag")
    return value if value and re.fullmatch(r'"[^"]*"', value) else None


def _request(url, headers, offset, validator):
    parsed = urlsplit(url)
    authority = parsed.netloc.rsplit("@", 1)[-1]
    clean_url = urlunsplit(parsed._replace(netloc=authority, fragment=""))
    request = urllib_request.Request(clean_url, headers={"User-Agent": "klygo/2.1", "Accept-Encoding": "identity"})
    if parsed.username is not None:
        credentials = f"{unquote(parsed.username)}:{unquote(parsed.password or '')}"
        basic = base64.b64encode(credentials.encode()).decode("ascii")
        request.add_unredirected_header("Authorization", f"Basic {basic}")
    for key, value in (headers or {}).items():
        # Caller credentials must not follow a redirect to a different origin.
        request.add_unredirected_header(key, value)
    if offset:
        request.add_header("Range", f"bytes={offset}-")
        if validator:
            request.add_header("If-Range", validator)
    return request


@dataclass
class _Partial:
    path: Path
    identity: tuple | None = None

    def reset(self):
        self.identity = None
        self.path.unlink(missing_ok=True)

    @property
    def size(self):
        return self.path.stat().st_size if self.path.is_file() else 0


def _http_transfer(url, partial, *, headers, timeout, chunk_size, resume, checksum):
    identity = partial.identity
    offset = partial.size if resume and identity and (identity[1] or checksum) else 0
    if not offset:
        partial.reset()
    validator = identity[1] if offset else None
    for _ in range(2):
        request = _request(url, headers, offset, validator)
        try:
            response = urllib_request.urlopen(request, timeout=timeout)
        except HTTPError as error:
            if offset and error.code in {412, 416}:
                error.close()
                partial.reset()
                offset = 0
                continue
            error.close()
            raise
        with response:
            response_headers = response.headers
            length = _length(response_headers)
            status = getattr(response, "status", 200)
            final_url = getattr(response, "geturl", lambda: None)() or request.full_url
            etag = _strong_etag(response_headers)
            if status == 206:
                content_range = _header(response_headers, "content-range") or ""
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                if not offset:
                    raise OSError("Server returned an unsolicited partial file")
                if match:
                    start, end, total = map(int, match.groups())
                    if (start == offset and end == total - 1 and start <= end
                            and (length is None or length == total - start)
                            and final_url == identity[0]
                            and (validator is None or etag == validator or (etag is None and checksum))
                            and (identity[2] is None or total == identity[2])):
                        length = total
                    else:
                        match = None
                if not match:
                    partial.reset()
                    offset = 0
                    continue
            else:
                offset = 0

            partial.identity = final_url, etag or (validator if offset else None), length
            with partial.path.open("ab" if offset else "wb") as output:
                while True:
                    try:
                        chunk = response.read(chunk_size)
                    except http.client.IncompleteRead as error:
                        output.write(error.partial)
                        raise
                    if not chunk:
                        break
                    output.write(chunk)
            _verify_length(partial, length)
            return _filename(url, response)
    raise OSError("Server did not return a valid complete response")


def _verify_length(partial, length):
    if length is not None and partial.size != length:
        if partial.size > length:
            partial.reset()
        raise OSError("Server response length did not match the transferred bytes")


def _ftp_identity(client, filename):
    try:
        size = client.size(filename)
    except ftplib.error_perm:
        size = None
    try:
        modified = client.sendcmd(f"MDTM {filename}")
    except ftplib.error_perm:
        modified = None
    return size, modified


def _ftp_transfer(url, partial, *, timeout, chunk_size, resume, checksum):
    parsed = urlsplit(url)
    filename = unquote(parsed.path.removeprefix("/"))
    if not filename or any(char in filename for char in "\r\n\0"):
        raise ValueError("FTP URL must contain a valid file path")

    with ftplib.FTP(timeout=timeout) as client:
        client.connect(parsed.hostname, parsed.port or 21)
        client.login(unquote(parsed.username or "anonymous"), unquote(parsed.password or ""))
        client.voidcmd("TYPE I")
        size, modified = _ftp_identity(client, filename)
        identity = size, modified
        offset = partial.size if (
            resume and partial.identity == identity and (checksum or (size is not None and modified))
            and (size is None or partial.size < size)
        ) else 0
        partial.identity = identity
        with partial.path.open("ab" if offset else "wb") as output:
            try:
                client.retrbinary(f"RETR {filename}", output.write, chunk_size, rest=offset or None)
            except ftplib.error_perm:
                if not offset:
                    raise
                output.seek(0)
                output.truncate()
                client.retrbinary(f"RETR {filename}", output.write, chunk_size)
        if modified is not None and _ftp_identity(client, filename) != identity:
            partial.reset()
            raise OSError("FTP resource changed during transfer")
        _verify_length(partial, size)
    return _filename(url)


def stream_url_to_file(
    url, path, *, headers, timeout, retries, chunk_size, resume,
    expected_size, checksum, algorithm,
):
    """Write verified bytes to a staging file and return the suggested filename."""
    partial = _Partial(path)
    ftp = urlsplit(url).scheme == "ftp"
    options = dict(timeout=timeout, chunk_size=chunk_size, resume=resume, checksum=checksum)
    for attempt in range(retries + 1):
        try:
            name = (_ftp_transfer(url, partial, **options) if ftp
                    else _http_transfer(url, partial, headers=headers, **options))
        except UnicodeError:
            raise ValueError("Invalid download URL encoding") from None
        except (OSError, EOFError, ftplib.Error, http.client.HTTPException) as error:
            if attempt == retries:
                context = f"HTTP {error.code}" if isinstance(error, HTTPError) else type(error).__name__
                raise OSError(f"Download failed ({context})") from None
        else:
            try:
                verify_downloaded_file(path, expected_size=expected_size, checksum=checksum, algorithm=algorithm)
            except (OSError, ValueError):
                partial.reset()
                if attempt == retries:
                    raise
            else:
                return name
        time.sleep(min(0.5 * (2**min(attempt, 3)), 4.0))

# `files.download`

```python
files.download(
    source, destination=None, overwrite=False, verbose=True, *,
    resume=True, timeout=60.0, retries=0, chunk_size=1024 * 1024,
    headers=None, checksum=None, algorithm="sha256", expected_size=None,
    cache=False, cache_dir=None, return_path=False,
)
```

Download one file from a direct HTTP, HTTPS, or FTP URL. Use a raw-file or
release-asset URL for GitHub, or a `/resolve/` file URL for Hugging Face.
Use [`files.copy()`](copy.md) for local files and
[`archive.extract()`](../../archive/api/extract.md) for downloaded archives.

`destination` is a directory and defaults to the current directory. The filename
comes from the HTTP response, redirected URL, or original URL. Set
`return_path=True` to receive the path as a `pathlib.Path`. The default return
value is `None`.

| Parameter | Behavior |
| --- | --- |
| `overwrite` | Replace an existing file only after the download passes verification. |
| `verbose` | Show download progress. |
| `resume` | Resume within a retry when the response can be matched to the partial file. Restart from byte zero when the server ignores or rejects the offset. |
| `timeout`, `retries`, `chunk_size` | Socket timeout in seconds, additional attempts, and bytes per read. |
| `headers` | HTTP request headers as a string mapping. Caller-provided headers apply to the initial request. |
| `checksum`, `algorithm`, `expected_size` | Verify a hexadecimal digest and byte count before publishing. |
| `cache`, `cache_dir` | Share verified downloads across callers. The default cache lives under `~/.klygo/resources/downloads/http`. Requests with caller headers, URL credentials, or signed query parameters bypass it. |

A cache hit respects `overwrite=False`. An existing destination can be reused
when it passes a supplied checksum or size check. Otherwise the call raises
`FileExistsError` or the integrity error. Network and size errors raise
`OSError`, while an invalid argument or checksum mismatch raises `ValueError`.
Transfer and integrity failures leave any existing destination intact.

## Example

```python
from klygo import archive, files

downloaded = files.download(
    "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip",
    "artifacts/coco128",
    cache=True,
    return_path=True,
)
archive.extract(downloaded, "artifacts/coco128")
```

The [standalone example](../../../examples/files/download.py) runs with a
local HTTP fixture. The [unit tests](../../../test/files/test_download.py)
cover response filenames, retries, resume, and integrity checks.

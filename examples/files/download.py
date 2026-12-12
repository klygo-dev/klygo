"""Download a file and reuse a verified cache with a local HTTP fixture."""

import sys

# Keep the neighboring copy.py from shadowing the standard library.
if sys.path and sys.path[0].replace("\\", "/").casefold().endswith("/examples/files"):
    sys.path.pop(0)

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from tempfile import TemporaryDirectory
from threading import Thread

from klygo import files


with TemporaryDirectory() as temporary:
    root = files.path(temporary)
    source = root / "source"
    files.mkdir(source)
    files.save(source / "payload.txt", "Direct download example", verbose=False)
    handler = partial(SimpleHTTPRequestHandler, directory=source)
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        worker = Thread(target=server.serve_forever)
        worker.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/payload.txt"
            downloaded = files.download(
                url, root / "downloads", cache=True, cache_dir=root / "cache",
                return_path=True, verbose=False,
            )
            cached = files.download(
                url, root / "second", cache=True, cache_dir=root / "cache",
                return_path=True, verbose=False,
            )
            print(downloaded.name, files.compare(downloaded, cached))
        finally:
            server.shutdown()
            worker.join()

"""Integrity verification for downloaded files."""

from pathlib import Path

from klygo.files.metadata import hash as file_hash


def verify_downloaded_file(
    path: Path,
    *,
    expected_size: int | None = None,
    checksum: str | None = None,
    algorithm: str = "sha256",
) -> None:
    """Validate length and checksum before publishing a file."""
    if not path.is_file():
        raise OSError(f"Downloaded file is missing: {path}")
    actual_size = path.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise OSError(f"Incomplete transfer: expected {expected_size} bytes, got {actual_size}")
    if checksum is not None and file_hash(path, algorithm=algorithm).lower() != checksum:
        raise ValueError("Checksum mismatch for downloaded file")

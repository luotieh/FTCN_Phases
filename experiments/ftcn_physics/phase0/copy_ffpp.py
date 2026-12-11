"""Resume a verified copy of FF++ MP4 files to a separate data directory."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.digest()


def copy_verified(source_root, destination_root):
    source_root = source_root.resolve(strict=True)
    destination_root = destination_root.resolve()
    if (source_root == destination_root or destination_root.is_relative_to(source_root)
            or source_root.is_relative_to(destination_root)):
        raise ValueError("Source and target must be separate directory trees")
    files = sorted(path for path in source_root.rglob("*.mp4") if path.is_file())
    if not files:
        raise ValueError(f"No MP4 files in {source_root}")
    destination_root.mkdir(parents=True, exist_ok=True)
    copied = 0
    for source in files:
        relative = source.relative_to(source_root)
        if not source.resolve().is_relative_to(source_root):
            raise ValueError(f"Source path leaves the source directory: {relative}")
        destination = destination_root / relative
        if not destination.resolve().is_relative_to(destination_root):
            raise ValueError(f"Target path leaves the target directory: {relative}")
        expected = sha256(source)
        if destination.exists():
            if sha256(destination) != expected:
                raise ValueError(f"Existing target differs from source: {destination}")
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".partial", delete=False) as handle:
                temporary = Path(handle.name)
                with source.open("rb") as original:
                    shutil.copyfileobj(original, handle)
            if sha256(temporary) != expected:
                raise OSError(f"Copy verification failed: {relative}")
            # Windows rename and POSIX hard link both refuse to overwrite a concurrent target.
            try:
                if os.name == "nt":
                    temporary.rename(destination)
                else:
                    destination.hardlink_to(temporary)
            except FileExistsError:
                if sha256(destination) != expected:
                    raise ValueError(f"Concurrent target differs from source: {destination}") from None
            else:
                copied += 1
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    print(f"Verified {len(files)} MP4 files. Copied {copied}; existing {len(files) - copied}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    copy_verified(args.source, args.destination)

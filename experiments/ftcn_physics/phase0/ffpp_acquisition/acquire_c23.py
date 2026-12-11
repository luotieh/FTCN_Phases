"""Download the five canonical FF++ groups using the authorized v4 endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from urllib.request import urlopen

import av


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from check_data import ffpp_rows


def authorized_release():
    script = HERE / "faceforensics_download_v4.py"
    spec = importlib.util.spec_from_file_location("faceforensics_v4", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved_argv = sys.argv
    try:
        sys.argv = [str(script), ".", "--server", "EU2"]
        configuration = module.parse_args()
    finally:
        sys.argv = saved_argv
    return configuration.base_url, module.FILELIST_URL


def release_pairs(directory):
    return {
        name: json.loads((directory / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("train", "val", "test")
    }


def verify_release_index(base_url, filename, pairs_by_split):
    with urlopen(base_url + "/" + filename, timeout=35) as response:
        pairs = json.loads(response.read(1024 * 128))
    actual = {tuple(sorted(pair)) for pair in pairs}
    expected = {tuple(sorted(pair)) for group in pairs_by_split.values() for pair in group}
    if len(pairs) != len(expected) or actual != expected:
        raise ValueError("EU2 source pairs differ from the fixed official splits")
    print(f"Verified EU2 file index: {len(pairs)} pairs", flush=True)


def pilot_paths(rows, pairs_by_split, count, seed):
    rng = random.Random(seed)
    ids = {value for pairs in pairs_by_split.values() for pair in rng.sample(pairs, count) for value in pair}
    return sorted(relative for relative in rows if set(Path(relative).stem.split("_")) <= ids)


def decode_first(path):
    with av.open(str(path)) as video:
        frame = next(video.decode(video=0), None)
        if frame is None or frame.pts is None:
            raise ValueError(f"No decodable first frame with PTS: {path.name}")


def download(root, base_url, relative):
    destination = root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        decode_first(destination)
        return destination.stat().st_size, "verified_existing"
    for attempt in range(3):
        temporary = None
        try:
            if shutil.disk_usage(root).free < 2 * 1024**3:
                raise OSError("Free disk space fell below 2 GiB")
            with urlopen(base_url + relative, timeout=35) as response:
                expected = response.headers.get("Content-Length")
                with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".partial", delete=False) as sink:
                    temporary = Path(sink.name)
                    shutil.copyfileobj(response, sink)
            size = temporary.stat().st_size
            if expected is not None and size != int(expected):
                raise ValueError(f"Truncated response: {size} of {expected} bytes")
            decode_first(temporary)
            temporary.replace(destination)
            return size, "downloaded"
        except (OSError, ValueError):
            if attempt == 2:
                raise
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        time.sleep(2 ** (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--pilot-pairs", type=int)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--compression", choices=("c23", "c40"), default="c23")
    parser.add_argument("--split", choices=("train", "val", "test"))
    args = parser.parse_args()
    if args.pilot_pairs is not None and not 1 <= args.pilot_pairs <= 70:
        parser.error("--pilot-pairs must be between 1 and 70")
    splits = HERE.parent / "ffpp_splits"
    rows, _ = ffpp_rows(splits)
    pairs = release_pairs(splits)
    base_url, index = authorized_release()
    verify_release_index(base_url, index, pairs)
    paths = sorted(rows) if args.pilot_pairs is None else pilot_paths(rows, pairs, args.pilot_pairs, args.seed)
    if args.split:
        paths = [relative for relative in paths if rows[relative][0] == args.split]
    remote_paths = {relative.replace("/c23/", f"/{args.compression}/"): rows[relative] for relative in paths}
    args.root.mkdir(parents=True, exist_ok=True)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    failed = 0
    with args.log.open("a", encoding="utf-8", buffering=1) as log, ThreadPoolExecutor(args.workers) as pool:
        downloads = {pool.submit(download, args.root, base_url, relative): relative for relative in remote_paths}
        for done, future in enumerate(as_completed(downloads), 1):
            relative = downloads[future]
            split, label = remote_paths[relative]
            entry = {"path": relative, "split": split, "label": label}
            try:
                entry["size_bytes"], entry["status"] = future.result()
            except (OSError, ValueError) as error:
                failed += 1
                entry.update(status="failed", error=str(error))
            print(json.dumps(entry), file=log)
            if done % 10 == 0 or done == len(paths):
                print(f"{done}/{len(paths)} checked, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

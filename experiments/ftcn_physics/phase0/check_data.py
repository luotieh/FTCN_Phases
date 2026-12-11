"""Check the three Phase 0 datasets against their release metadata."""

import argparse
from collections import Counter
import json
from pathlib import Path, PurePosixPath


SPLITS = {"train": 360, "val": 70, "test": 70}
METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
CELEB_FOLDERS = {"Celeb-real": 0, "YouTube-real": 0, "Celeb-synthesis": 1}
PREVIEW_FOLDERS = {"original_videos": "real", "method_A": "fake", "method_B": "fake"}


def video_path(value, allowed_folders):
    path = PurePosixPath(value)
    if len(path.parts) != 2 or path.parts[0] not in allowed_folders:
        raise ValueError(f"Unexpected release path: {value!r}")
    name = path.name
    if not name.endswith(".mp4") or any(character in name for character in '\\:*?"<>|'):
        raise ValueError(f"Invalid video file name: {name!r}")
    return path.as_posix()


def ffpp_rows(splits):
    source_split = {}
    rows = {}
    for split, count in SPLITS.items():
        file = splits / f"{split}.json"
        pairs = json.loads(file.read_text(encoding="utf-8-sig"))
        if len(pairs) != count:
            raise ValueError(f"{file}: got {len(pairs)} pairs, expected {count}")
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError(f"{file}: invalid pair {pair!r}")
            for source in pair:
                if not isinstance(source, str) or len(source) != 3 or not source.isascii() or not source.isdecimal():
                    raise ValueError(f"{file}: invalid source ID {source!r}")
                if source in source_split:
                    raise ValueError(f"Repeated source ID {source}: {source_split[source]} and {split}")
                source_split[source] = split
                rows[f"original_sequences/youtube/c23/videos/{source}.mp4"] = (split, 0)
            a, b = pair
            for method in METHODS:
                for left, right in ((a, b), (b, a)):
                    rows[f"manipulated_sequences/{method}/c23/videos/{left}_{right}.mp4"] = (split, 1)
    ffpp_folders = ["original_sequences/youtube/c23/videos"] + [
        f"manipulated_sequences/{method}/c23/videos" for method in METHODS
    ]
    return rows, ffpp_folders


def celeb_rows(root):
    rows = {}
    listing = root / "List_of_testing_videos.txt"
    for line in listing.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        raw_label, value = line.split()
        relative = video_path(value, CELEB_FOLDERS)
        label = CELEB_FOLDERS[relative.split("/")[0]]
        if raw_label not in ("0", "1") or 1 - int(raw_label) != label or relative in rows:
            raise ValueError(f"{listing}: conflicting or duplicate row {line!r}")
        rows[relative] = ("test", label)
    if len(rows) != 518:
        raise ValueError(f"{listing}: got {len(rows)} unique test entries, expected 518")
    if set(rows.values()) != {("test", 0), ("test", 1)}:
        raise ValueError(f"{listing}: missing one test label")
    return rows, CELEB_FOLDERS


def unique_release_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in release JSON metadata")
    return result


def preview_rows(root):
    file = root / "dataset.json"
    meta = json.loads(file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_release_keys)
    rows = {}
    for value, entry in meta.items():
        relative = video_path(value, PREVIEW_FOLDERS)
        expected = PREVIEW_FOLDERS[relative.split("/")[0]]
        label, split = entry["label"], entry["set"]
        if label != expected or split not in ("train", "val", "test") or relative in rows:
            raise ValueError(f"{file}: conflicting or duplicate record {value!r}")
        rows[relative] = (split, int(label == "fake"))
    if len(rows) < 5000:
        raise ValueError(f"{file}: only {len(rows)} entries, fewer than the approximately 5,000 in Preview")
    available = set(rows.values())
    if not {(split, label) for split in ("train", "test") for label in (0, 1)} <= available:
        raise ValueError(f"{file}: Preview metadata lacks train or test entries")
    return rows, PREVIEW_FOLDERS


def check_decode(path):
    import av

    with av.open(str(path)) as container:
        frame = next(container.decode(video=0), None)
    if frame is None or frame.pts is None or frame.time_base is None:
        raise ValueError("Missing first video frame or timestamp")
    return {"width": frame.width, "height": frame.height, "first_pts_seconds": float(frame.pts * frame.time_base)}


def audit(root, read_rows, samples, require_exact=False):
    if root is None or not root.is_dir():
        return {"status": "missing_root", "root": str(root) if root else None}
    try:
        rows, folders = read_rows(root)
        actual = {p.relative_to(root).as_posix() for folder in folders if (root / folder).is_dir()
                  for p in (root / folder).glob("*.mp4") if p.is_file()}
        missing = sorted(set(rows) - actual)
        unlisted = actual - set(rows)
        present = sorted(set(rows) & actual)
        counts = Counter(f"{split}:{label}" for split, label in (rows[p] for p in present))
        decode_checks = []
        sampled = Counter()
        for relative in present:
            group = rows[relative]
            if sampled[group] >= samples:
                continue
            sampled[group] += 1
            try:
                detail = check_decode(root / relative)
            except (OSError, ImportError, ValueError, IndexError) as exc:
                detail = {"error": str(exc)}
            decode_checks.append({"path": relative, "split": group[0], "label": group[1], **detail})
        complete = not missing and not (require_exact and unlisted) and not any("error" in x for x in decode_checks)
        return {"status": "passed_preflight" if complete else "incomplete",
                "root": str(root), "metadata_entries": len(rows), "videos_on_disk": len(actual),
                "matched_by_split_and_internal_label": dict(counts), "missing_count": len(missing),
                "missing_examples": missing[:10], "outside_metadata_count": len(unlisted),
                "decode_samples": decode_checks}
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        return {"status": "metadata_error", "root": str(root), "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ffpp", type=Path)
    parser.add_argument("--ffpp-only", action="store_true")
    parser.add_argument("--ffpp-splits", type=Path, default=Path(__file__).with_name("ffpp_splits"))
    parser.add_argument("--celeb-df", type=Path)
    parser.add_argument("--dfdc-preview", type=Path)
    parser.add_argument("--samples-per-class-and-split", type=int, default=2)
    args = parser.parse_args()
    if args.samples_per_class_and_split < 1:
        parser.error("--samples-per-class-and-split must be positive")
    count = args.samples_per_class_and_split
    report = {"FF++ C23": audit(args.ffpp, lambda _: ffpp_rows(args.ffpp_splits), count, require_exact=True)}
    if not args.ffpp_only:
        report["Celeb-DF-v2"] = audit(args.celeb_df, celeb_rows, count)
        report["DFDC Preview"] = audit(args.dfdc_preview, preview_rows, count, require_exact=True)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0 if all(record["status"] == "passed_preflight" for record in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())

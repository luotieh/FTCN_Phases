"""Prepare reproducible, source-split FF++ C23 clips for FTCN-RGB."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np


PHASE0 = Path(__file__).resolve().parents[1] / "phase0"
sys.path.insert(0, str(PHASE0))
from check_data import ffpp_rows


class FaceTrackError(ValueError):
    """The sampled clip missed the minimum face coverage."""


def sha256(path):
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for block in iter(lambda: file.read(2**20), b""):
            digest.update(block)
        return digest.hexdigest()


def face_candidates(detector, rgb):
    height, width = rgb.shape[:2]
    scale = 320 / max(height, width)
    rgb_small = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((320, 320, 3), np.uint8)
    h, w = rgb_small.shape[:2]
    canvas[:h, :w] = rgb_small[:, :, ::-1]
    _, candidates = detector.detect(canvas)
    if candidates is None:
        return np.empty((0, 15), np.float32)
    candidates[:, :14:2] *= width / w
    candidates[:, 1:14:2] *= height / h
    centers = candidates[:, :2] + candidates[:, 2:4] / 2
    return candidates[((centers >= 0) & (centers < [width, height])).all(axis=1)]


def select_face(candidates, previous):
    area = candidates[:, 2] * candidates[:, 3]
    if previous is None:
        return candidates[area.argmax()]
    start = np.maximum(candidates[:, :2], previous[:2])
    end = np.minimum(candidates[:, :2] + candidates[:, 2:4], previous[:2] + previous[2:4])
    overlap = np.maximum(end - start, 0).prod(axis=1)
    iou = overlap / (area + previous[2] * previous[3] - overlap)
    return candidates[iou.argmax()] if iou.max() >= 0.1 else None


def sample_video(path, relative, split, detector, length, size, seed, attempt):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frame_count = stream.frames
        if frame_count == 0:
            frame_count = sum(1 for _ in container.decode(stream))
            container.seek(0, stream=stream)
        if frame_count < length:
            raise ValueError(f"Only {frame_count} frames for clip length {length}")
        max_start = frame_count - length
        token = hashlib.sha256(f"{seed}/{relative}".encode()).digest()
        start = int.from_bytes(token[:8], "big") % (max_start + 1) if split == "train" else max_start // 2
        if attempt:
            start = max_start * (2, 1, 3, 0, 4)[attempt - 1] // 4
        first = max(start - 1, 0)
        rgb_frames, times, detections = [], [], []
        previous = None
        for index, frame in enumerate(container.decode(stream)):
            if index < first:
                continue
            if frame.pts is None or frame.time_base is None:
                raise ValueError("Video frame has no presentation timestamp")
            rgb = frame.to_ndarray(format="rgb24")
            candidates = face_candidates(detector, rgb)
            face = select_face(candidates, previous) if len(candidates) else None
            if face is not None:
                previous = face
            detections.append(face)
            rgb_frames.append(rgb)
            times.append(float(frame.pts * frame.time_base))
            if index == start + length - 1:
                break
        width, height = stream.width, stream.height
        fps = float(stream.average_rate) if stream.average_rate else None
        duration = float(stream.duration * stream.time_base) if stream.duration is not None else None
        codec = stream.codec_context.name
    if len(rgb_frames) != start + length - first or np.any(np.diff(times) <= 0):
        raise ValueError("Clip has missing frames or non-increasing timestamps")
    offset = start - first
    observed = [face for face in detections[offset:] if face is not None]
    if len(observed) < 0.75 * length:
        raise FaceTrackError(f"Face track detected in only {len(observed)}/{length} clip frames")
    boxes = np.asarray(observed)[:, :4]
    left, top = boxes[:, :2].min(axis=0)
    right, bottom = (boxes[:, :2] + boxes[:, 2:]).max(axis=0)
    side = min(width, height, int(np.ceil(1.3 * max(right - left, bottom - top))))
    x = int(np.clip((left + right - side) / 2, 0, width - side))
    y = int(np.clip((top + bottom - side) / 2, 0, height - side))
    interpolation = cv2.INTER_AREA if side >= size else cv2.INTER_LINEAR
    crops = np.stack([cv2.resize(rgb[y:y + side, x:x + side], (size, size), interpolation=interpolation)
                      for rgb in rgb_frames])
    landmarks = np.full((len(crops), 5, 2), np.nan, np.float32)
    boxes_original = np.full((len(crops), 4), np.nan, np.float32)
    face_scores = np.zeros(len(crops), np.float32)
    for i, face in enumerate(detections):
        if face is not None:
            landmarks[i] = (face[4:14].reshape(5, 2) - [x, y]) * (size / side)
            boxes_original[i] = face[:4]
            face_scores[i] = face[14]
    metadata = dict(width=width, height=height, fps=fps, frame_count=frame_count,
                    first_frame=first, clip_offset=offset, clip_length=length, pts_seconds=times,
                    duration_seconds=duration, codec=codec, decoder=f"PyAV {av.__version__}",
                    crop_xy_side=[x, y, side], detected_clip_frames=len(observed), sampling_attempt=attempt)
    return crops, landmarks, face_scores, boxes_original, metadata


def prepare_clip(path, relative, split, detector, length, size, seed):
    # Use the same fallback locations without consulting labels or method names.
    for attempt in range(6):
        try:
            return sample_video(path, relative, split, detector, length, size, seed, attempt)
        except FaceTrackError:
            if attempt == 5:
                raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--face-model", type=Path, required=True)
    parser.add_argument("--acquisition-log", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--length", type=int, default=16)
    parser.add_argument("--size", type=int, default=224)
    args = parser.parse_args()
    rows, _ = ffpp_rows(PHASE0 / "ffpp_splits")
    acquired = [json.loads(line) for line in args.acquisition_log.read_text(encoding="utf-8").splitlines()]
    files = sorted({row["path"] for row in acquired if row["status"] != "failed"})
    if not files or not set(files) <= rows.keys():
        raise ValueError("Acquisition log does not match the official FF++ file index")
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.jsonl").exists():
        raise ValueError("A complete RGB manifest already exists. Choose a new output for a different run.")
    cv2.setNumThreads(1)
    score_threshold = 0.75
    detector = cv2.FaceDetectorYN.create(str(args.face_model), "", (320, 320), score_threshold, 0.3, 100)
    face_model_sha = sha256(args.face_model)
    digests, counts, failures = {}, Counter(), []
    pending = args.output / "manifest.jsonl.partial"
    with pending.open("w", encoding="utf-8") as manifest:
        for i, relative in enumerate(files, 1):
            split, label = rows[relative]
            path = args.data / relative
            digest = sha256(path)
            previous_split = digests.setdefault(digest, split)
            if previous_split != split:
                raise ValueError(f"Duplicate video payload across {previous_split} and {split}: {relative}")
            try:
                crops, landmarks, face_scores, boxes, sampling = prepare_clip(
                    path, relative, split, detector, args.length, args.size, args.seed)
            except (OSError, ValueError, cv2.error) as error:
                failures.append({"relative": relative, "split": split, "label": label, "error": str(error)})
                continue
            cache = Path("clips") / Path(relative).with_suffix(".npz")
            target = args.output / cache
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.with_suffix(".partial").open("wb") as output:
                np.savez_compressed(output, rgb=crops, landmarks=landmarks, face_scores=face_scores,
                                    bbox_original_xywh=boxes)
            target.with_suffix(".partial").replace(target)
            row = dict(relative=relative, cache=cache.as_posix(), split=split, label=label,
                       method=relative.split("/")[1], video_sha256=digest, face_model_sha256=face_model_sha,
                       dataset="FaceForensics++", compression="c23", video_id=Path(relative).stem,
                       source_video_ids=Path(relative).stem.split("_"), decode_status="clip_decoded", manifest_version=2,
                       face_score_threshold=score_threshold, seed=args.seed, size=args.size, **sampling)
            manifest.write(json.dumps(row) + "\n")
            counts[f"{split}/{label}"] += 1
            if i % 10 == 0:
                print(f"{i}/{len(files)} clips checked", flush=True)
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    print(json.dumps(dict(requested=len(files), counts=counts, failed=len(failures))), flush=True)
    if failures:
        raise SystemExit("Failed clips require review before training")
    pending.replace(args.output / "manifest.jsonl")


if __name__ == "__main__":
    main()

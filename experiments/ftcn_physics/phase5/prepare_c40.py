"""Prepare paired FF++ compression and controlled perturbation test clips."""

import argparse
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from prepare_rgb import face_candidates, select_face, sha256


CONDITIONS = ("c40", "blur", "resize", "brightness", "frame_drop")


def perturb(image, previous, condition, frame_index):
    if condition == "blur":
        return cv2.GaussianBlur(image, (5, 5), 1.2, borderType=cv2.BORDER_REFLECT_101)
    if condition == "resize":
        h, w = image.shape[:2]
        smaller = cv2.resize(image, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.resize(smaller, (w, h), interpolation=cv2.INTER_LINEAR)
    if condition == "brightness":
        return cv2.convertScaleAbs(image, alpha=0.7)
    if condition == "frame_drop" and previous is not None and frame_index % 4 == 3:
        return previous
    return image


def decode_pair(data, row, detector, condition):
    relative = row["relative"].replace("/c23/", "/c40/") if condition == "c40" else row["relative"]
    path = data / relative
    x, y, side = row["crop_xy_side"]
    size = row["size"]
    start = row["first_frame"]
    times = row["pts_seconds"]
    rgb, landmarks, scores = [], [], []
    previous_face = previous_image = None
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if (stream.width, stream.height) != (row["width"], row["height"]):
            raise ValueError(f"Paired resolution mismatch: {relative}")
        for i, frame in enumerate(container.decode(stream)):
            if i < start:
                if condition == "frame_drop" and i + 1 == start and start % 4 == 3:
                    previous_image = frame.to_ndarray(format="rgb24")
                continue
            if frame.pts is None or abs(float(frame.pts * frame.time_base) - times[i - start]) > 1e-6:
                raise ValueError(f"Paired PTS mismatch at frame {i}: {relative}")
            image = frame.to_ndarray(format="rgb24")
            image = perturb(image, previous_image, condition, i)
            previous_image = image
            candidates = face_candidates(detector, image)
            centers = candidates[:, :2] + candidates[:, 2:4] / 2
            inside = ((centers >= [x, y]) & (centers < [x + side, y + side])).all(axis=1)
            candidates = candidates[inside]
            face = select_face(candidates, previous_face) if len(candidates) else None
            if face is None:
                landmarks.append(np.full((5, 2), np.nan, np.float32))
                scores.append(0.0)
            else:
                previous_face = face
                landmarks.append((face[4:14].reshape(5, 2) - [x, y]) * (size / side))
                scores.append(face[14])
            interpolation = cv2.INTER_AREA if side >= size else cv2.INTER_LINEAR
            rgb.append(cv2.resize(image[y:y + side, x:x + side], (size, size), interpolation=interpolation))
            if len(rgb) == len(times):
                break
    if len(rgb) != len(times):
        raise ValueError(f"Too few aligned test frames: {relative}")
    compression = "c40" if condition == "c40" else "c23"
    updated = dict(row, relative=relative, c23_relative=row["relative"], compression=compression, condition=condition,
                   video_sha256=sha256(path),
                   cache=(Path("clips") / Path(relative).with_suffix(".npz")).as_posix(),
                   detected_clip_frames=int(np.count_nonzero(scores[row["clip_offset"]:])))
    return updated, np.stack(rgb), np.float32(landmarks), np.float32(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("c23_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--face-model", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, default="c40")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = [json.loads(line) for line in args.c23_manifest.read_text(encoding="utf-8").splitlines()]
    tests = [row for row in rows if row["split"] == "test"]
    if not tests:
        raise ValueError("C23 manifest has no test videos")
    cv2.setNumThreads(1)
    face_sha = sha256(args.face_model)
    scores = {row["face_score_threshold"] for row in tests}
    if len(scores) != 1 or any(row["face_model_sha256"] != face_sha for row in tests):
        raise ValueError("Paired test requires the matching C23 face model and detector settings")
    detector = cv2.FaceDetectorYN.create(str(args.face_model), "", (320, 320), scores.pop(), 0.3, 100)
    pending = args.output / "manifest.jsonl.partial"
    with pending.open("w", encoding="utf-8") as file:
        for row in tests:
            updated, rgb, landmarks, scores = decode_pair(args.data, row, detector, args.condition)
            target = args.output / updated["cache"]
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, rgb=rgb, landmarks=landmarks, face_scores=scores)
            file.write(json.dumps(updated) + "\n")
    pending.replace(args.output / "manifest.jsonl")
    print(f"PASS {len(tests)} {args.condition} clips match C23 frame indices, time stamps and crop", flush=True)


if __name__ == "__main__":
    main()

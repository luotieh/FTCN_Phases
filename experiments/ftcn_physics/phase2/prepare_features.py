"""Cache, audit, and visualize paired motion inputs for the shared FF++ manifest."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import yaml

from physics_features import MODALITIES, create_flow, extract, phase_kernels


def as_display(channel, limit, signed):
    value = channel / max(limit, 1e-6)
    if signed:
        value = (value + 1) / 2
    image = np.uint8(np.clip(value, 0, 1) * 255)
    color = cv2.COLORMAP_TWILIGHT_SHIFTED if signed else cv2.COLORMAP_VIRIDIS
    return cv2.applyColorMap(image, color)


def caption(image, text):
    annotated = cv2.copyMakeBorder(image, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32))
    cv2.putText(annotated, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
    return annotated


def visualize(output, row, rgb, fields, rigid):
    height, width = rgb.shape[1:3]
    index = row["clip_length"] // 2
    common_limit = np.percentile(np.abs(np.stack([fields["flow"][index], rigid[index], fields["physical"][index]])), 98)
    rgb_tile = caption(cv2.cvtColor(rgb[row["clip_offset"] + index], cv2.COLOR_RGB2BGR), "RGB")
    blank = np.zeros((height + 24, width, 3), np.uint8)
    grid = [np.hstack((rgb_tile, blank, blank))]
    labels = {"residual": ("delta R", "delta G", "delta B"), "flow": ("u", "v", "magnitude"),
              "gradient": ("delta Sobel x", "delta Sobel y", "delta magnitude"),
              "phase": ("cos", "sin", "confidence"), "physical": ("residual u", "residual v", "magnitude")}
    for name in MODALITIES:
        frame = fields[name][index]
        limit = common_limit if name in ("flow", "physical") else np.percentile(np.abs(frame), 98)
        limit = 1 if name == "phase" else limit
        grid.append(np.hstack([caption(as_display(frame[..., i], limit, i < 2 or name in ("residual", "gradient")),
                                       name + " " + label) for i, label in enumerate(labels[name])]))
    name = f"{row['split']}_{row['method']}_{Path(row['relative']).stem}"
    cv2.imwrite(str(output / f"{name}.png"), np.vstack(grid))
    motion = [caption(as_display(value[index, ..., 2], common_limit, False), label)
              for value, label in ((rigid, "Rigid magnitude"), (fields["flow"], "Observed magnitude"),
                                   (fields["physical"], "Residual magnitude"))]
    cv2.imwrite(str(output / f"{name}_rigid.png"), np.hstack(motion))


def audit(name, value, mask, length, size):
    if value.shape != (length, size, size, 3) or value.dtype != np.float32 or not np.isfinite(value).all():
        raise ValueError(f"{name}: invalid shape, dtype, or nonfinite motion field")
    if np.any(value[~mask] != 0):
        raise ValueError(f"{name}: invalid measurements must be marked and zero-filled")
    if name in ("flow", "physical"):
        np.testing.assert_allclose(value[..., 2], np.linalg.norm(value[..., :2], axis=-1), atol=1e-5)
    if name in ("phase", "residual") and np.max(np.abs(value)) > 1.00001:
        raise ValueError(f"{name}: channel outside the expected unit range")


def median_seconds(values):
    return {key: float(np.median([row[key] for row in values])) for key in values[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("features.yaml"))
    parser.add_argument("--opencv-threads", type=int, default=2)
    parser.add_argument("--normalization-from", type=Path, help="Reuse C23 train normalization for locked evaluation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    figures = args.output / "visualizations"
    figures.mkdir()
    raw_config = args.config.read_bytes()
    config_hash = hashlib.sha256(raw_config).hexdigest()
    config = yaml.safe_load(raw_config)
    (args.output / "features.yaml").write_bytes(raw_config)
    raw_manifest = args.manifest.read_bytes()
    manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
    rows = [json.loads(line) for line in raw_manifest.splitlines()]
    frozen_stats = None
    if args.normalization_from:
        frozen_stats = json.loads(args.normalization_from.read_text(encoding="utf-8"))
        if frozen_stats["config_sha256"] != config_hash or frozen_stats["normalization_fit_split"] != "train":
            raise ValueError("Frozen normalization does not match the motion feature settings")
    elif not any(row["split"] == "train" for row in rows):
        raise ValueError("Test-only caches require --normalization-from")
    cv2.setNumThreads(args.opencv_threads)
    flow = create_flow(config)
    kernels = phase_kernels(config["phase"])
    stats = {name: [0, np.zeros(3), np.zeros(3)] for name in MODALITIES}
    coverage = {name: Counter() for name in MODALITIES}
    totals = Counter()
    timing = []
    depicted = set()
    with (args.output / "feature_manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for index, row in enumerate(rows, 1):
            if shutil.disk_usage(args.output).free < 2 * 1024**3:
                raise OSError("Less than 2 GiB free during feature caching")
            offset, length, size = (row[key] for key in ("clip_offset", "clip_length", "size"))
            if offset not in (0, 1) or (not offset and row["first_frame"] != 0):
                raise ValueError(f"{row['relative']}: unexpected predecessor frame")
            if len(row["pts_seconds"]) != length + offset or np.any(np.diff(row["pts_seconds"]) <= 0):
                raise ValueError(f"{row['relative']}: invalid timestamp order")
            with np.load(args.manifest.parent / row["cache"], allow_pickle=False) as rgb_cache:
                rgb, landmarks, scores = (rgb_cache[key] for key in ("rgb", "landmarks", "face_scores"))
            fields, masks, rigid, quality, timings = extract(rgb, landmarks, scores, offset, config, flow, kernels)
            timing.append(timings)
            records = {}
            for name in MODALITIES:
                value, mask = fields[name], masks[name]
                audit(name, value, mask, length, size)
                cache = Path(name) / Path(row["relative"]).with_suffix(".npz")
                target = args.output / cache
                target.parent.mkdir(parents=True, exist_ok=True)
                field = value.astype(np.float16)
                if not np.isfinite(field).all():
                    raise ValueError(f"{row['relative']}: overflow storing {name}")
                with target.with_suffix(".partial").open("wb") as output:
                    np.savez_compressed(output, field=field.transpose(0, 3, 1, 2), valid=mask)
                target.with_suffix(".partial").replace(target)
                totals[name] += target.stat().st_size
                coverage[name]["valid"] += int(mask.sum())
                coverage[name]["total"] += mask.size
                records[name] = dict(cache=cache.as_posix(), shape=[length, 3, size, size], valid=int(mask.sum()),
                                     mask_elements=mask.size, dtype="float16", extractor=name)
                if frozen_stats is None and row["split"] == "train":
                    valid = field[mask].reshape(-1, 3).astype(np.float64)
                    stats[name][0] += len(valid)
                    stats[name][1] += valid.sum(axis=0)
                    stats[name][2] += (valid ** 2).sum(axis=0)
            group = (row["split"], row["label"])
            if group not in depicted:
                visualize(figures, row, rgb, fields, rigid)
                depicted.add(group)
            frame_indices = list(range(row["first_frame"] + offset, row["first_frame"] + offset + length))
            manifest.write(json.dumps(dict(dataset="FF++", compression=row.get("compression", "c23"),
                                           split=row["split"], label=row["label"],
                                           relative=row["relative"], video_sha256=row["video_sha256"],
                                           pts_seconds=row["pts_seconds"][offset:], frame_indices=frame_indices,
                                           config_sha256=config_hash, normalization_version=1,
                                           modalities=records, physical_quality=quality, seconds=timings)) + "\n")
            if index == 1 or index % 10 == 0 or index == len(rows):
                print(f"{index}/{len(rows)} clips passed five feature audits", flush=True)
    if frozen_stats:
        normalization = frozen_stats["normalization"]
        normalization_manifest_hash = frozen_stats.get("normalization_manifest_sha256", frozen_stats["rgb_manifest_sha256"])
    else:
        normalization = {}
        normalization_manifest_hash = manifest_hash
        for name, (count, total, squared) in stats.items():
            if not count:
                raise ValueError(f"No valid training values for {name}")
            mean = total / count
            std = np.sqrt(np.maximum(squared / count - mean ** 2, config["eps"] ** 2))
            normalization[name] = dict(pixels=count, mean=mean.tolist(), std=std.tolist())
    result = dict(config_sha256=config_hash, rgb_manifest_sha256=manifest_hash,
                  normalization_manifest_sha256=normalization_manifest_hash,
                  normalization_fit_split="train", normalization=normalization, coverage=coverage,
                  cache_bytes=totals, seconds_per_clip_median=median_seconds(timing),
                  opencv=cv2.__version__, opencv_threads=args.opencv_threads, videos=len(rows))
    (args.output / "feature_report.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n",
                                                     encoding="utf-8")
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

"""Train and evaluate the pinned DeepfakeBench FTCN on shared FF++ clips."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
from time import perf_counter

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch

from ftcn_runtime import TRAINING, WEIGHTS, load_ftcn


MODALITIES = ("rgb", "residual", "flow", "gradient", "phase", "physical")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def read_manifest(path, length, size):
    splits = {"train": [], "val": [], "test": []}
    source_splits, payload_splits, videos = {}, {}, set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        split, relative = row["split"], row["relative"]
        if row["label"] not in (0, 1) or row["clip_length"] != length or row["size"] != size:
            raise ValueError(f"Unexpected label or clip shape for {relative}")
        if relative in videos:
            raise ValueError(f"Duplicate manifest record: {relative}")
        videos.add(relative)
        for source in Path(relative).stem.split("_"):
            if source_splits.setdefault(source, split) != split:
                raise ValueError(f"Source {source} crosses official splits")
        if payload_splits.setdefault(row["video_sha256"], split) != split:
            raise ValueError(f"Duplicate payload across splits: {relative}")
        splits[split].append(row)
    for split, rows in splits.items():
        if {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"Both classes are needed in {split}")
    return splits


class MotionInput:
    def __init__(self, directory, modality, rgb_manifest, splits):
        self.directory = directory
        self.modality = modality
        report = json.loads((directory / "feature_report.json").read_text(encoding="utf-8"))
        if report["rgb_manifest_sha256"] != digest(rgb_manifest) or report["normalization_fit_split"] != "train":
            raise ValueError("Feature cache was built with a different RGB manifest or normalization split")
        self.config_sha256 = report["config_sha256"]
        self.normalization_manifest_sha256 = report.get("normalization_manifest_sha256", report["rgb_manifest_sha256"])
        self.statistics = report["normalization"][modality]
        self.mean = np.float32(self.statistics["mean"]).reshape(1, 3, 1, 1)
        self.std = np.float32(self.statistics["std"]).reshape(1, 3, 1, 1)
        if digest(directory / "features.yaml") != self.config_sha256 or not np.all(self.std > 0):
            raise ValueError("Feature settings or normalization are invalid")
        lines = (directory / "feature_manifest.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        self.rows = {row["relative"]: row for row in records}
        if len(self.rows) != len(records) or len(records) != sum(map(len, splits.values())):
            raise ValueError("Feature cache must cover the same unique videos as the RGB manifest")
        for rows in splits.values():
            for rgb in rows:
                derived = self.rows[rgb["relative"]]
                offset = rgb["clip_offset"]
                start = rgb["first_frame"] + offset
                indices = list(range(start, start + rgb["clip_length"]))
                if (derived["config_sha256"] != self.config_sha256 or derived["frame_indices"] != indices
                        or derived["pts_seconds"] != rgb["pts_seconds"][offset:]
                        or any(derived[key] != rgb[key] for key in ("video_sha256", "split", "label"))):
                    raise ValueError(f"Feature temporal metadata mismatch for {rgb['relative']}")

    def tensor(self, row):
        record = self.rows[row["relative"]]["modalities"][self.modality]
        with np.load(self.directory / record["cache"], allow_pickle=False) as cache:
            field, valid = cache["field"], cache["valid"]
        length, size = row["clip_length"], row["size"]
        expected_mask = (length, size, size) if self.modality == "phase" else (length,)
        if field.shape != (length, 3, size, size) or field.dtype != np.float16 or valid.shape != expected_mask:
            raise ValueError(f"Invalid motion cache: {row['relative']}")
        valid = valid[:, None] if self.modality == "phase" else valid[:, None, None, None]
        normalized = np.where(valid, (field.astype(np.float32) - self.mean) / self.std, 0)
        if not np.isfinite(normalized).all():
            raise ValueError(f"Nonfinite motion input: {row['relative']}")
        return torch.from_numpy(normalized).unsqueeze(0)


def example(cache_root, row, device, motion=None):
    if motion is not None:
        return {"image": motion.tensor(row).to(device), "label": torch.tensor([row["label"]], device=device)}
    offset, length = row["clip_offset"], row["clip_length"]
    with np.load(cache_root / row["cache"], allow_pickle=False) as stored:
        clip = stored["rgb"][offset:offset + length]
    if clip.dtype != np.uint8 or clip.shape != (length, row["size"], row["size"], 3):
        raise ValueError(f"Invalid RGB cache for {row['relative']}")
    image = torch.from_numpy(clip).permute(0, 3, 1, 2).unsqueeze(0).to(device=device, dtype=torch.float32)
    return {"image": image.div_(127.5).sub_(1), "label": torch.tensor([row["label"]], device=device)}


def forward_logits(model, batch, inference=False):
    # Capture the upstream transformer's score immediately before its sigmoid.
    logits = []
    handle = model.resnet.head.sigmoid.register_forward_pre_hook(lambda _, inputs: logits.append(inputs[0]))
    try:
        model(batch, inference=inference)
    finally:
        handle.remove()
    return logits[0].float().flatten()


def score(model, cache_root, rows, device, motion=None):
    model.eval()
    grouped = defaultdict(list)
    metadata = {}
    with torch.inference_mode():
        for row in rows:
            logit = forward_logits(model, example(cache_root, row, device, motion), inference=True).item()
            if not np.isfinite(logit):
                raise ValueError(f"Invalid prediction for {row['relative']}: {logit}")
            grouped[row["relative"]].append(logit)
            metadata[row["relative"]] = row
    scores = []
    for relative, logits in grouped.items():
        logit = float(np.mean(logits))
        row = metadata[relative]
        scores.append(dict(relative=relative, label=row["label"], method=row["method"], clips=len(logits),
                           mean_logit=logit, probability=float(np.exp(-np.logaddexp(0, -logit)))))
    return scores


def labels_and_scores(predictions):
    return (np.asarray([row["label"] for row in predictions]),
            np.asarray([row["probability"] for row in predictions]))


def val_threshold(predictions):
    y, p = labels_and_scores(predictions)
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    valid = np.isfinite(thresholds)
    # sklearn orders thresholds high to low, so the first maximum is conservative.
    return float(thresholds[valid][np.argmax((tpr - fpr)[valid])])


def metrics(predictions, threshold):
    y, p = labels_and_scores(predictions)
    logits = np.asarray([row["mean_logit"] for row in predictions])
    fpr, tpr, _ = roc_curve(y, logits, drop_intermediate=False)
    fnr = 1 - tpr
    # Linear interpolation between neighboring ROC operating points at FPR = FNR.
    eer = np.interp(0, fpr - fnr, fpr)
    result = dict(videos=len(y), real=int((y == 0).sum()), fake=int(y.sum()), auc=roc_auc_score(y, logits),
                  ap=average_precision_score(y, logits), eer=float(eer))
    for name, cutoff in (("fixed_0_5", 0.5), ("val_youden", threshold)):
        predicted = p >= cutoff
        true_positive = int(np.count_nonzero(predicted & (y == 1)))
        false_positive = int(np.count_nonzero(predicted & (y == 0)))
        result[name] = dict(threshold=cutoff, acc=float((predicted == y).mean()),
                            precision=true_positive / max(int(predicted.sum()), 1),
                            recall=true_positive / result["fake"], fpr=false_positive / result["real"])
    return result


def save_predictions(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--modality", choices=MODALITIES, default="rgb")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--clip-length", type=int)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable")
    if args.modality != "rgb" and args.features is None:
        parser.error("Motion modalities require --features")
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    amp = device.type == "cuda"
    detector, config = load_ftcn()
    config["clip_size"] = args.clip_length or (16 if args.pilot else 32)
    splits = read_manifest(args.manifest, config["clip_size"], config["resolution"])
    if not args.pilot and {key: len(rows) for key, rows in splits.items()} != {"train": 3600, "val": 700, "test": 700}:
        raise ValueError("Full FF++ uses 3600/700/700 videos. Use --pilot for limited data.")
    config.update(train_dataset=["FaceForensics++ C23 train"], test_dataset=["FaceForensics++ C23 test"],
                  train_batchSize=1, test_batchSize=1, workers=0, nEpochs=args.epochs,
                  manualSeed=args.seed, loss_func="binary_cross_entropy_with_logits")
    motion = None if args.modality == "rgb" else MotionInput(args.features, args.modality, args.manifest, splits)
    provenance = dict(config=config, seed=args.seed, pilot=args.pilot, modality=args.modality,
                      feature_config_sha256=motion.config_sha256 if motion else None,
                      normalization=motion.statistics if motion else dict(mean=config["mean"], std=config["std"]),
                      amp="float16" if amp else "none",
                      manifest_sha256=digest(args.manifest), weights_sha256=digest(WEIGHTS),
                      roles={split: len(rows) for split, rows in splits.items()},
                      torch=str(torch.__version__), device=torch.cuda.get_device_name() if amp else "CPU",
                      upstream_commit=subprocess.check_output(["git", "-C", str(TRAINING), "rev-parse", "HEAD"],
                                                                text=True).strip())
    save_json(args.output / "config.json", provenance)
    model = detector(config).to(device)
    h = config["optimizer"]["adam"]
    optimizer = torch.optim.Adam(model.parameters(), lr=h["lr"], betas=(h["beta1"], h["beta2"]),
                                 eps=h["eps"], weight_decay=h["weight_decay"], amsgrad=h["amsgrad"], foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=256, enabled=amp)
    best_auc, best_predictions = -1.0, None
    cache_root = args.manifest.parent
    training_start = perf_counter()
    with (args.output / "training.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for epoch in range(1, args.epochs + 1):
            order = list(splits["train"])
            random.shuffle(order)
            model.train()
            updates = 0
            for step, row in enumerate(order, 1):
                batch = example(cache_root, row, device, motion)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=amp):
                    logits = forward_logits(model, batch)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, batch["label"].float())
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at epoch {epoch} step {step}")
                scaler.scale(loss).backward()
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= old_scale
                updates += int(updated)
                item = dict(epoch=epoch, step=step, loss=loss.item(), optimizer_update=updated)
                print(json.dumps(item), file=log)
                if step == 1 or step % 10 == 0 or step == len(order):
                    print(json.dumps(item), flush=True)
                del batch, logits, loss
            if not updates:
                raise RuntimeError(f"No optimizer update succeeded in epoch {epoch}")
            val = score(model, cache_root, splits["val"], device, motion)
            val_metrics = metrics(val, val_threshold(val))
            print(json.dumps(dict(epoch=epoch, validation=val_metrics)), file=log)
            if val_metrics["auc"] > best_auc:
                best_auc, best_predictions = val_metrics["auc"], val
                pending = args.output / "best.partial"
                torch.save(dict(model=model.state_dict(), epoch=epoch), pending)
                pending.replace(args.output / "best.pt")
    training_seconds = perf_counter() - training_start
    del optimizer, scaler
    model.zero_grad(set_to_none=True)
    checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"], strict=True)
    reloaded_val = score(model, cache_root, splits["val"], device, motion)
    np.testing.assert_allclose(labels_and_scores(reloaded_val)[1], labels_and_scores(best_predictions)[1],
                               rtol=0, atol=1e-7)
    threshold = val_threshold(reloaded_val)
    save_predictions(args.output / "val_predictions.csv", reloaded_val)
    save_json(args.output / "selected_threshold.json", dict(epoch=checkpoint["epoch"], threshold=threshold))
    test = score(model, cache_root, splits["test"], device, motion)
    save_predictions(args.output / "test_predictions.csv", test)
    result = dict(epoch=checkpoint["epoch"], checkpoint_reload_verified=True, training_seconds=training_seconds,
                  gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated() if amp else None,
                  val=metrics(reloaded_val, threshold), test=metrics(test, threshold))
    save_json(args.output / "metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()

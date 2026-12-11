"""Evaluate paired FF++ test conditions with locked C23 models and thresholds."""

import argparse
import csv
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase1"))
from train_rgb import MODALITIES, MotionInput, digest, load_ftcn, metrics, save_json, save_predictions, score


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("c23_manifest", type=Path)
    parser.add_argument("test_manifest", type=Path)
    parser.add_argument("test_features", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--condition", choices=("c40", "blur", "resize", "brightness", "frame_drop"), default="c40")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    c23 = [json.loads(line) for line in args.c23_manifest.read_text(encoding="utf-8").splitlines()]
    test = [json.loads(line) for line in args.test_manifest.read_text(encoding="utf-8").splitlines()]
    c23_by_name = {row["relative"]: row for row in c23 if row["split"] == "test"}
    if len(c23_by_name) != len(test) or set(c23_by_name) != {row["c23_relative"] for row in test}:
        raise ValueError("Paired test video IDs do not match uniquely")
    compared = ("split", "label", "method", "first_frame", "clip_offset", "clip_length", "size", "pts_seconds",
                "crop_xy_side", "face_model_sha256")
    for row in test:
        original = c23_by_name[row["c23_relative"]]
        default_condition = row.get("compression")
        if row.get("condition", default_condition) != args.condition or any(row[key] != original[key] for key in compared):
            raise ValueError(f"Paired alignment mismatch: {row['relative']}")
    manifest_hash = digest(args.c23_manifest)
    model_class, _ = load_ftcn()
    device = torch.device(args.device)
    test_by_name = {row["relative"]: row["c23_relative"] for row in test}
    results = []
    for modality in MODALITIES:
        run = args.runs / f"{modality}_seed{args.seed}"
        training = read_json(run / "config.json")
        if training["manifest_sha256"] != manifest_hash or training["modality"] != modality:
            raise ValueError(f"Checkpoint provenance mismatch for {modality}")
        config = dict(training["config"], pretrained=None)
        model = model_class(config).to(device)
        checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=True)
        heldout = read_json(run / "selected_threshold.json")
        if heldout["epoch"] != checkpoint["epoch"]:
            raise ValueError(f"Threshold was selected for a different checkpoint: {modality}")
        motion = None if modality == "rgb" else MotionInput(args.test_features, modality, args.test_manifest,
                                                            {"test": test})
        if motion and (motion.normalization_manifest_sha256 != manifest_hash or training["normalization"] != motion.statistics
                       or training["feature_config_sha256"] != motion.config_sha256):
            raise ValueError(f"Paired evaluation must use frozen C23 normalization for {modality}")
        predictions = score(model, args.test_manifest.parent, test, device, motion)
        for row in predictions:
            row["c23_relative"] = test_by_name[row["relative"]]
        save_predictions(args.output / f"{modality}_{args.condition}.csv", predictions)
        result = metrics(predictions, heldout["threshold"])
        c23_metrics = read_json(run / "metrics.json")["test"]
        summary = dict(modality=modality, seed=args.seed, checkpoint_sha256=digest(run / "best.pt"),
                       c23=c23_metrics, condition=args.condition, evaluation=result,
                       delta_auc=result["auc"] - c23_metrics["auc"])
        results.append(summary)
        print(f"PASS {modality}: C23 AUC {c23_metrics['auc']:.4f}, {args.condition} AUC {result['auc']:.4f}", flush=True)
        del model, checkpoint
    save_json(args.output / "paired_metrics.json", results)
    with (args.output / "paired_auc.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("modality", "seed", "videos", "condition", "c23_auc", "evaluation_auc", "delta_auc"))
        for row in results:
            writer.writerow((row["modality"], row["seed"], row["evaluation"]["videos"], row["condition"], row["c23"]["auc"],
                             row["evaluation"]["auc"], row["delta_auc"]))


if __name__ == "__main__":
    main()

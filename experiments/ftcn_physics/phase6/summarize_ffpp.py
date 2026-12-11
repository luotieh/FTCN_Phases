"""Build verified FF++ diagnostic tables and plots from saved video predictions."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score


MODALITIES = ("rgb", "residual", "flow", "gradient", "phase", "physical")
CONDITIONS = ("c40", "blur", "resize", "brightness", "frame_drop")
METHODS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_file(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def video_auc(rows):
    return float(roc_auc_score([int(row["label"]) for row in rows], [float(row["mean_logit"]) for row in rows]))


def heatmap(path, columns, matrix, title, subtitle):
    figure, axis = plt.subplots(figsize=(8.2, 4.6), layout="constrained")
    art = axis.imshow(matrix, cmap="cividis", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(len(columns)), columns)
    axis.set_yticks(range(len(MODALITIES)), (name.upper() if name == "rgb" else name.capitalize() for name in MODALITIES))
    axis.set_title(subtitle, loc="left", fontsize=9, color="#444444", pad=9)
    figure.suptitle(title, fontsize=15, fontweight="bold")
    for row, values in enumerate(matrix):
        for col, value in enumerate(values):
            axis.text(col, row, f"{value:.3f}", color="black" if value >= 0.55 else "white",
                      ha="center", va="center", fontsize=10)
    axis.tick_params(length=0, pad=8)
    for spine in axis.spines.values():
        spine.set_visible(False)
    figure.colorbar(art, ax=axis, label="Video ROC-AUC", fraction=0.045, pad=0.03)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("paired", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    domains = {name: {r["modality"]: r for r in json_file(args.paired / f"{name}_eval" / "paired_metrics.json")}
               for name in CONDITIONS}
    domain_scores, method_scores = [], []
    for modality in MODALITIES:
        run = args.runs / f"{modality}_seed{args.seed}"
        predictions = csv_file(run / "test_predictions.csv")
        original = json_file(run / "metrics.json")["test"]
        observed_auc = video_auc(predictions)
        np.testing.assert_allclose(observed_auc, original["auc"], rtol=0, atol=1e-12)
        common = {row["relative"]: (row["label"], row["method"]) for row in predictions}
        if len(common) != len(predictions):
            raise ValueError(f"Duplicate C23 test prediction for {modality}")
        wide = dict(modality=modality, c23=observed_auc)
        for condition in CONDITIONS:
            summary = domains[condition][modality]
            paired = csv_file(args.paired / f"{condition}_eval" / f"{modality}_{condition}.csv")
            keys = {row["c23_relative"]: (row["label"], row["method"]) for row in paired}
            if keys != common or len(paired) != len(common) or summary["seed"] != args.seed:
                raise ValueError(f"Mismatched paired predictions for {modality}, {condition}")
            if original["val_youden"]["threshold"] != summary["evaluation"]["val_youden"]["threshold"]:
                raise ValueError(f"Threshold changed for {modality}, {condition}")
            wide[condition] = video_auc(paired)
            np.testing.assert_allclose(wide[condition], summary["evaluation"]["auc"], rtol=0, atol=1e-12)
        domain_scores.append(wide)
        genuine = [row for row in predictions if row["label"] == "0"]
        group = dict(modality=modality)
        for method in METHODS:
            fake = [row for row in predictions if row["label"] == "1" and row["method"] == method]
            group[method] = video_auc(genuine + fake)
        method_scores.append(group)
    write_csv(args.output / "robustness_auc.csv", domain_scores)
    write_csv(args.output / "method_auc.csv", method_scores)
    videos = len(predictions)
    real = len(genuine)
    subtitle = f"FF++ pilot | seed {args.seed} | {videos} paired test videos ({real} real)"
    conditions = ("c23", *CONDITIONS)
    heatmap(args.output / "robustness_auc.png", ("C23", "C40", "Blur", "Resize", "Brightness", "Frame drop"),
            [[row[key] for key in conditions] for row in domain_scores], "FF++ compression and perturbations", subtitle)
    heatmap(args.output / "method_auc.png", METHODS, [[row[key] for key in METHODS] for row in method_scores],
            "FF++ C23 AUC by manipulation method", f"FF++ pilot | seed {args.seed} | {real} real test videos reused across method groups")
    print(f"PASS {len(MODALITIES) * len(conditions)} condition AUCs and {len(MODALITIES) * len(METHODS)} method AUCs", flush=True)


if __name__ == "__main__":
    main()

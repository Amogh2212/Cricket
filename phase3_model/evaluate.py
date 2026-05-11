"""Evaluate on the test set."""
import os
import json
import csv
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import classification_report, accuracy_score, f1_score

from phase3_model.dataset import CricketShotDataset
from phase3_model.model import CricketShotLSTM
from torch.utils.data import DataLoader

MODEL_PATH      = "models/shot_classifier.pt"
CONFIG_PATH     = "models/shot_classifier_config.json"
LABEL_MAP_PATH  = "data/label_map.json"
NORM_MEAN_PATH  = "models/norm_mean.npy"
NORM_STD_PATH   = "models/norm_std.npy"
REPORT_PATH     = "outputs/classification_report.txt"
MISCLASSIFIED_PATH = "outputs/misclassified_samples.csv"
SPLITS_DIR      = "data/splits"
SEQUENCE_DIR    = "data/sequences"
BATCH_SIZE      = 32

def require_file(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")


def load_split_filenames(split: str, class_names: list[str]) -> list[str]:
    filenames = []
    split_dir = Path(SEQUENCE_DIR) / split
    for class_name in class_names:
        class_dir = split_dir / class_name
        if not class_dir.exists():
            continue
        filenames.extend(str(Path(split) / class_name / path.name) for path in sorted(class_dir.glob("*.npy")))
    return filenames


def write_misclassified_report(
    filenames: list[str],
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
):
    rows = []
    for filename, true_idx, pred_idx, prob_row in zip(filenames, labels, preds, probs):
        if int(true_idx) == int(pred_idx):
            continue
        top2 = np.argsort(prob_row)[-2:][::-1]
        rows.append({
            "filename": filename,
            "true_label": class_names[int(true_idx)],
            "predicted_label": class_names[int(pred_idx)],
            "confidence": f"{float(prob_row[int(pred_idx)]):.4f}",
            "second_label": class_names[int(top2[1])],
            "second_confidence": f"{float(prob_row[int(top2[1])]):.4f}",
        })

    os.makedirs("outputs", exist_ok=True)
    with open(MISCLASSIFIED_PATH, "w", newline="") as f:
        fieldnames = ["filename", "true_label", "predicted_label", "confidence", "second_label", "second_confidence"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Misclassified report saved: {MISCLASSIFIED_PATH} ({len(rows)} rows)")

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for path in [MODEL_PATH, CONFIG_PATH, LABEL_MAP_PATH, NORM_MEAN_PATH, NORM_STD_PATH]:
        require_file(path)
    
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}
    class_names  = [idx_to_label[i] for i in range(len(label_map))]

    norm_mean = np.load(NORM_MEAN_PATH)
    norm_std  = np.load(NORM_STD_PATH)

    test_dataset = CricketShotDataset(
        X_path=os.path.join(SPLITS_DIR, "X_test.npy"),
        y_path=os.path.join(SPLITS_DIR, "y_test.npy"),
        normalise=config.get("normalise", True),
        stats=(norm_mean, norm_std),
        pose_normalise=config.get("pose_normalise", False),
        add_velocity=config.get("add_velocity", False),
        clean_data=config.get("clean_data", True),
        cleaning_config=config.get("cleaning"),
        split_name="test",
    )
    test_filenames = load_split_filenames("test", class_names)
    if len(test_filenames) == len(test_dataset.kept_indices):
        test_filenames = [test_filenames[i] for i in test_dataset.kept_indices]
    else:
        print("Warning: could not align test filenames with split array order.")
        test_filenames = [f"test_sample_{i}" for i in range(len(test_dataset))]
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = CricketShotLSTM.from_config(CONFIG_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device).eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            logits = model(X_batch.to(device))
            probs = torch.softmax(logits, dim=-1)
            all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
            all_labels.extend(y_batch.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds, all_labels, all_probs = np.array(all_preds), np.array(all_labels), np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")
    report = classification_report(all_labels, all_preds, target_names=class_names, digits=4, zero_division=0)
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1_macro:.4f}")
    print(f"Weighted F1: {f1_weighted:.4f}\n")
    print(report)

    max_probs = all_probs.max(axis=1)
    print("\nConfidence threshold analysis:")
    print(f"{'Threshold':>10}  {'Coverage':>10}  {'Accuracy':>10}")
    for threshold in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]:
        mask = max_probs >= threshold
        if mask.sum() == 0:
            continue
        threshold_accuracy = accuracy_score(all_labels[mask], all_preds[mask])
        print(f"{threshold:>10.2f}  {mask.mean() * 100:>9.1f}%  {threshold_accuracy * 100:>9.2f}%")

    os.makedirs("outputs", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(f"Accuracy:    {accuracy:.4f}\n")
        f.write(f"Macro F1:    {f1_macro:.4f}\n")
        f.write(f"Weighted F1: {f1_weighted:.4f}\n\n")
        f.write(report)

    write_misclassified_report(test_filenames, all_labels, all_preds, all_probs, class_names)

    return all_labels, all_preds, class_names, all_probs

if __name__ == "__main__":
    main()

"""Phase 2 — Step 3: Inspect sequences.

Loads sequences from ``data/sequences/train/<class>/``, plots:
- class distribution
- trajectory of key joints over 30 frames
"""
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEQUENCE_DIR = PROJECT_ROOT / "data" / "sequences"
LABELS_CSV   = PROJECT_ROOT / "data" / "labels.csv"
OUTPUT_DIR   = PROJECT_ROOT / "data" / "plots"

JOINT_NAMES = {
    "left_wrist":     15,
    "right_wrist":    16,
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_hip":       23,
    "right_hip":      24,
}


def load_labels(split_filter="train") -> dict[str, str]:
    """Returns {filename: label} for the specified split."""
    mapping = {}
    if not LABELS_CSV.exists():
        return mapping
    with open(LABELS_CSV) as f:
        for row in csv.DictReader(f):
            if row.get("split") == split_filter:
                mapping[row["filename"]] = row["label"]
    return mapping


def compute_motion_score(seq: np.ndarray) -> float:
    diffs = np.diff(seq, axis=0)
    return float(np.mean(np.abs(diffs)))


def plot_class_distribution(label_counts: dict[str, int]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    
    labels = sorted(label_counts.keys())
    counts = [label_counts[L] for L in labels]
    colors = ["#2196F3" if c >= 30 else "#FF5722" for c in counts]
    
    bars = ax.bar(labels, counts, color=colors)
    ax.axhline(30, color="green", linestyle="--", linewidth=1.5, label="Target (30)")
    
    ax.set_title("Training Set Distribution — Sequences per Shot Type", fontsize=14)
    ax.set_ylabel("Number of sequences")
    ax.set_xlabel("Shot type")
    plt.xticks(rotation=30, ha="right")
    
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                str(count), ha="center", fontsize=10)
                
    ax.legend()
    plt.tight_layout()
    path = OUTPUT_DIR / "class_distribution.png"
    plt.savefig(str(path), dpi=150)
    print(f"Saved: {path}")


def plot_keypoint_trajectory(seq: np.ndarray, label: str, name: str):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    frames = range(seq.shape[0])
    
    for joint_name, joint_idx in JOINT_NAMES.items():
        x_vals = seq[:, joint_idx * 4]
        y_vals = seq[:, joint_idx * 4 + 1]
        axes[0].plot(frames, x_vals, label=joint_name, linewidth=1.5)
        axes[1].plot(frames, y_vals, label=joint_name, linewidth=1.5)
        
    axes[0].set_title(f"X-coordinates — {label} — {name}", fontsize=12)
    axes[0].set_ylabel("X (normalised)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)
    
    axes[1].set_title("Y-coordinates over time")
    axes[1].set_ylabel("Y (normalised)")
    axes[1].set_xlabel("Frame")
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    path = OUTPUT_DIR / f"trajectory_{label}.png"
    plt.savefig(str(path), dpi=150)
    plt.close()


def main():
    mapping = load_labels(split_filter="train")
    if not mapping:
        print(f"No train labels found in {LABELS_CSV}. Run extract first.")
        return 0

    label_counts = Counter(mapping.values())
    motion_scores = {}
    plotted = set()
    
    print(f"Loading {len(mapping)} train sequences...")
    for filename, label in mapping.items():
        filepath = SEQUENCE_DIR / filename
        if not filepath.exists():
            continue
        seq = np.load(str(filepath))
        motion_scores[filename] = compute_motion_score(seq)
        
        if label not in plotted:
            plot_keypoint_trajectory(seq, label, Path(filename).name)
            plotted.add(label)

    print("\n1. Class distribution:")
    for label, count in sorted(label_counts.items()):
        status = "✅" if count >= 30 else f"⚠️ need {30 - count} more"
        print(f"   {label:<12} {count:>4} {status}")
    
    plot_class_distribution(label_counts)

    if motion_scores:
        scores = list(motion_scores.values())
        print("\n2. Motion score stats (train):")
        print(f"   Mean: {np.mean(scores):.5f}")
        print(f"   Min:  {np.min(scores):.5f}")
        print(f"   Max:  {np.max(scores):.5f}")
        print(f"   Std:  {np.std(scores):.5f}")
        
        low_thresh = np.mean(scores) - 2 * np.std(scores)
        low_motion = sorted([(f, s) for f, s in motion_scores.items() if s < low_thresh], key=lambda x: x[1])
        print(f"\n   Lowest motion sequences (motion < {low_thresh:.5f}): {len(low_motion)}")
        for f, s in low_motion[:10]:
            print(f"     {f:<40} {s:.5f}")

    print(f"\nAll plots saved to: {OUTPUT_DIR}")
    return 0

if __name__ == "__main__":
    sys.exit(main())

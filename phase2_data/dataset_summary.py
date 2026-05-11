"""Phase 2 — Step 6: Dataset summary.

Extend data/dataset_summary.csv with sequence-level stats.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LABELS_CSV   = PROJECT_ROOT / "data" / "labels.csv"
SUMMARY_CSV  = PROJECT_ROOT / "data" / "dataset_summary.csv"
SPLITS_DIR   = PROJECT_ROOT / "data" / "splits"

CLASSES = ["cover", "defense", "flick", "hook", "late_cut",
           "lofted", "pull", "square_cut", "straight", "sweep"]


def main():
    if not LABELS_CSV.exists():
        print("No labels.csv found.")
        return 1

    with open(LABELS_CSV) as f:
        records = list(csv.DictReader(f))

    # Calculate seq counts per (split, class)
    counts = {}
    for r in records:
        key = (r["split"], r["label"])
        counts[key] = counts.get(key, 0) + 1

    # Read existing summary
    existing_rows = []
    header = []
    if SUMMARY_CSV.exists():
        with open(SUMMARY_CSV) as f:
            reader = csv.reader(f)
            header = next(reader)
            if header[0] != "scope":
                # Old format, convert it
                header = ["scope"] + header
                for row in reader:
                    existing_rows.append(["phase1_clips"] + row)
            else:
                existing_rows = list(reader)

    # Make new header if it doesn't exist
    if not header:
        header = ["scope", "split", "class_name", "n_clips", "n_sequences", "mean_duration_s", "mean_fps"]

    # Rewrite with phase2 appends
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        
        # Write existing Phase 1
        for row in existing_rows:
            if row[0] == "phase1_clips":
                writer.writerow(row)
                
        # Append Phase 2 sequences
        for split in ["train", "val", "test"]:
            for cls in CLASSES:
                c = counts.get((split, cls), 0)
                writer.writerow(["phase2_seqs", split, cls, "", str(c), "", ""])

    print("Phase 2 stats appended to dataset_summary.csv")
    print("\nSummary counts:")
    train_c = {cls: counts.get(("train", cls), 0) for cls in CLASSES}
    for cls, c in train_c.items():
        status = "✅" if c >= 30 else "⚠️ low"
        print(f"  train {cls:<12} {c:>4}  {status}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

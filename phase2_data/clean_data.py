"""Phase 2 — Step 4: Clean and filter bad samples across all splits.

Iterate every sequence under ``data/sequences/``, reject if broken/static/noisy,
move rejects to ``data/sequences_backup/``, and rewrite ``data/labels.csv``.
"""
import csv
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEQUENCE_DIR = PROJECT_ROOT / "data" / "sequences"
LABELS_CSV   = PROJECT_ROOT / "data" / "labels.csv"
BACKUP_DIR   = PROJECT_ROOT / "data" / "sequences_backup"

MIN_MOTION_SCORE   = 0.002
MAX_MOTION_SCORE   = 0.08
MIN_AVG_VISIBILITY = 0.60


def compute_motion_score(seq: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(seq, axis=0))))


def compute_avg_visibility(seq: np.ndarray) -> float:
    # 3, 7, 11...
    return float(np.mean(seq[:, 3::4]))


def audit_sequence(seq: np.ndarray) -> tuple[bool, str]:
    if seq.shape != (30, 132):
        return False, f"Wrong shape {seq.shape}"
    if np.any(np.isnan(seq)) or np.any(np.isinf(seq)):
        return False, "Contains NaN/Inf"
        
    motion = compute_motion_score(seq)
    if motion < MIN_MOTION_SCORE:
        return False, f"Static (motion={motion:.4f} < {MIN_MOTION_SCORE})"
    if motion > MAX_MOTION_SCORE:
        return False, f"Noisy (motion={motion:.4f} > {MAX_MOTION_SCORE})"
        
    vis = compute_avg_visibility(seq)
    if vis < MIN_AVG_VISIBILITY:
        return False, f"Poor vis (avg={vis:.3f} < {MIN_AVG_VISIBILITY})"
        
    return True, "ok"


def main():
    if not LABELS_CSV.exists():
        print("No labels.csv found.")
        return 1

    with open(LABELS_CSV) as f:
        records = list(csv.DictReader(f))

    kept = []
    removed = []
    
    print(f"Cleaning {len(records)} sequences...")
    for row in records:
        filepath = SEQUENCE_DIR / row["filename"]
        if not filepath.exists():
            continue
            
        seq = np.load(str(filepath))
        valid, reason = audit_sequence(seq)
        
        if valid:
            kept.append(row)
        else:
            # Backup
            backup_path = BACKUP_DIR / row["filename"]
            backup_path.parent.mkdir(parents=True, exist_ok=True)
            filepath.rename(backup_path)
            removed.append((row["filename"], row["label"], reason))

    # Rewrite
    with open(LABELS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label", "split"])
        writer.writeheader()
        writer.writerows(kept)

    print(f"\nBefore: {len(records)}")
    print(f"Kept:   {len(kept)}")
    print(f"Removed:{len(removed)} (backed up to {BACKUP_DIR})")
    
    if removed:
        print("\nRemoval reasons:")
        reasons = Counter(r[2].split(" (")[0] for r in removed)
        for r, c in reasons.most_common():
            print(f"  {r:<20}: {c}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

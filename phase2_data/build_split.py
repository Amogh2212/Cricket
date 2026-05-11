"""Phase 2 — Step 5: Build splits.

Stack existing folder splits into X_/y_ arrays without reshuffling.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SEQUENCE_DIR = PROJECT_ROOT / "data" / "sequences"
LABEL_MAP    = PROJECT_ROOT / "data" / "label_map.json"
SPLITS_DIR   = PROJECT_ROOT / "data" / "splits"

SPLITS  = ["train", "val", "test"]
CLASSES = ["cover", "defense", "flick", "hook", "late_cut",
           "lofted", "pull", "square_cut", "straight", "sweep"]


def main():
    if not LABEL_MAP.exists():
        print("No label_map.json found.")
        return 1
        
    with open(LABEL_MAP) as f:
        lmap = json.load(f)

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    
    for split in SPLITS:
        X, y = [], []
        split_dir = SEQUENCE_DIR / split
        if not split_dir.exists():
            print(f"Skipping {split}, directory not found.")
            continue
            
        for cls in CLASSES:
            cls_dir = split_dir / cls
            if not cls_dir.exists():
                continue
                
            for np_file in sorted(cls_dir.glob("*.npy")):
                seq = np.load(str(np_file))
                X.append(seq)
                y.append(lmap[cls])
                
        if X:
            X_arr = np.stack(X)
            y_arr = np.array(y, dtype=np.int64)
            np.save(str(SPLITS_DIR / f"X_{split}.npy"), X_arr)
            np.save(str(SPLITS_DIR / f"y_{split}.npy"), y_arr)
            print(f"Split {split}: X shape {X_arr.shape}, y shape {y_arr.shape}")
            
            # Print class distribution for this split
            counts = np.bincount(y_arr, minlength=len(CLASSES))
            dist = " ".join(f"{c}:{counts[lmap[c]]}" for c in CLASSES)
            print(f"  {dist}")
            
    return 0


if __name__ == "__main__":
    sys.exit(main())

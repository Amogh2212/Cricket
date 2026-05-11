"""Sanity-check MediaPipe pose detection on the downloaded cricket-shot dataset.

For each class in ``data/raw_videos/train/<class>/``, sample a few clips, run the
pose landmarker on the middle frame, and report the per-class detection rate.

If a class consistently fails (< ~80%) we know broadcast camera framing is too
small/distant for MediaPipe and Phase 2 will need to crop/zoom that class.

    python phase1_pose/check_dataset_pose.py [--samples N]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from pose_landmarker_utils import build_pose_landmarker, create_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "data" / "raw_videos" / "train"


def middle_frame(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(n // 2, 0))
    ret, frame = cap.read()
    cap.release()
    return frame if ret else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5,
                        help="Number of clips to sample per class (default 5)")
    parser.add_argument("--root", type=Path, default=TRAIN_DIR,
                        help="Root containing <class>/*.mp4 subfolders")
    args = parser.parse_args()

    if not args.root.is_dir():
        print(f"ERROR: {args.root} not found. Run download_cricketshot.py first.")
        return 1

    classes = sorted(p.name for p in args.root.iterdir() if p.is_dir())
    if not classes:
        print(f"ERROR: no class subfolders under {args.root}")
        return 1

    pose = build_pose_landmarker(mode="image")
    print(f"Sampling up to {args.samples} clips per class from {args.root}\n")
    print(f"{'class':<12} {'n_sampled':>9} {'detected':>9} {'rate':>7}")
    print("-" * 42)

    overall_total = 0
    overall_hits = 0
    weak_classes: list[str] = []

    video_exts = {".avi", ".mp4", ".mov", ".mkv"}
    for cls in classes:
        clips = sorted(
            p for p in (args.root / cls).iterdir()
            if p.is_file() and p.suffix.lower() in video_exts
        )[: args.samples]
        n = len(clips)
        hits = 0
        for clip in clips:
            frame = middle_frame(clip)
            if frame is None:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.detect(create_image(rgb))
            if results.pose_landmarks:
                hits += 1
        rate = (hits / n) if n else 0.0
        print(f"{cls:<12} {n:>9} {hits:>9} {rate:>6.0%}")
        overall_total += n
        overall_hits += hits
        if n > 0 and rate < 0.8:
            weak_classes.append(cls)

    print("-" * 42)
    overall_rate = (overall_hits / overall_total) if overall_total else 0.0
    print(f"{'TOTAL':<12} {overall_total:>9} {overall_hits:>9} {overall_rate:>6.0%}")

    if weak_classes:
        print(f"\nClasses below 80% detection: {', '.join(weak_classes)}")
        print("Phase 2 will need cropping / zooming for these.")
    else:
        print("\nAll classes >= 80% pose-detection rate.")

    pose.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

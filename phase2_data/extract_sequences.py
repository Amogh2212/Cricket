"""Phase 2 — Step 2: Extract keypoint sequences from videos.

Core pipeline. For each (split, class, clip):
1. Build a video-mode landmarker.
2. For each frame, run detect_for_video.
3. Extract critical joints, reject frame if visibility < MIN_VISIBILITY.
4. Slide a window (len=30, step=10) over kept frames.
5. Save .npy and add to labels.csv.

    python phase2_data/extract_sequences.py
"""
import csv
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmarkerResult

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phase1_pose.pose_landmarker_utils import build_pose_landmarker, create_image

# ── Configuration ─────────────────────────────────────────────────────────────
PROJECT_ROOT   = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR  = PROJECT_ROOT / "data" / "raw_videos"
SEQUENCE_DIR   = PROJECT_ROOT / "data" / "sequences"
LABELS_CSV     = PROJECT_ROOT / "data" / "labels.csv"
LABEL_MAP_FILE = PROJECT_ROOT / "data" / "label_map.json"

SEQUENCE_LENGTH = 30
OVERLAP         = 20
MIN_VISIBILITY  = float(os.getenv("MIN_VISIBILITY", "0.4"))
RESAMPLE_SHORT_CLIPS = os.getenv("RESAMPLE_SHORT_CLIPS", "0").strip() == "1"
MIN_VALID_FRAMES_FOR_RESAMPLE = int(os.getenv("MIN_VALID_FRAMES_FOR_RESAMPLE", "15"))
MAX_VIDEOS_PER_CLASS = int(os.getenv("MAX_VIDEOS_PER_CLASS", "0"))
ONLY_SPLIT = os.getenv("ONLY_SPLIT", "").strip()
ONLY_CLASS = os.getenv("ONLY_CLASS", "").strip()

SPLITS  = ["train", "val", "test"]
CLASSES = ["cover", "defense", "flick", "hook", "late_cut",
           "lofted", "pull", "square_cut", "straight", "sweep"]


def extract_keypoints(results: PoseLandmarkerResult) -> np.ndarray | None:
    """Returns a (132,) array: [x0,y0,z0,vis0, ...], or None if bad visibility."""
    if not results.pose_landmarks or not results.pose_landmarks[0]:
        return None

    landmarks = results.pose_landmarks[0]
    if len(landmarks) != 33:
        return None

    # Check critical cricket joints: wrists (15,16), shoulders (11,12), hips (23,24)
    CRITICAL_JOINTS = [11, 12, 15, 16, 23, 24]
    for joint_idx in CRITICAL_JOINTS:
        if landmarks[joint_idx].visibility < MIN_VISIBILITY:
            return None

    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks]
    ).flatten()


def extract_sequences_from_video(video_path: Path) -> tuple[list[np.ndarray], int, int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], 0, 0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    all_keypoints = []
    total_frames = 0

    # One landmarker per video
    pose = build_pose_landmarker(mode="video")
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        total_frames += 1
            
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = create_image(rgb)
        timestamp_ms = int(frame_idx / fps * 1000)
        
        results = pose.detect_for_video(mp_img, timestamp_ms)
        kp = extract_keypoints(results)
        if kp is not None:
            all_keypoints.append(kp)
            
        frame_idx += 1

    cap.release()
    pose.close()

    if len(all_keypoints) < SEQUENCE_LENGTH:
        if RESAMPLE_SHORT_CLIPS and len(all_keypoints) >= MIN_VALID_FRAMES_FOR_RESAMPLE:
            indices = np.linspace(0, len(all_keypoints) - 1, SEQUENCE_LENGTH).round().astype(int)
            seq = np.array([all_keypoints[i] for i in indices])
            if seq.shape == (SEQUENCE_LENGTH, 132):
                return [seq], total_frames, len(all_keypoints)
        return [], total_frames, len(all_keypoints)

    sequences = []
    step = SEQUENCE_LENGTH - OVERLAP
    # Make sure step > 0
    step = max(1, step)
    
    for start in range(0, len(all_keypoints) - SEQUENCE_LENGTH + 1, step):
        end = start + SEQUENCE_LENGTH
        seq = np.array(all_keypoints[start:end])
        if seq.shape == (SEQUENCE_LENGTH, 132):
            sequences.append(seq)

    return sequences, total_frames, len(all_keypoints)


def main() -> int:
    print(f"Creating output directory: {SEQUENCE_DIR}")
    SEQUENCE_DIR.mkdir(parents=True, exist_ok=True)
    partial_run = bool(ONLY_SPLIT or ONLY_CLASS or MAX_VIDEOS_PER_CLASS > 0)
    
    records: list[dict] = []
    total_sequences = 0
    per_class_count: dict[str, int] = {c: 0 for c in CLASSES}

    # Generate label map
    label_map = {c: i for i, c in enumerate(CLASSES)}
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump(label_map, f, indent=2)

    for split in SPLITS:
        if ONLY_SPLIT and split != ONLY_SPLIT:
            continue

        for cls in CLASSES:
            if ONLY_CLASS and cls != ONLY_CLASS:
                continue

            # Recreate folder structure for sequences
            cls_out_dir = SEQUENCE_DIR / split / cls
            cls_out_dir.mkdir(parents=True, exist_ok=True)
            
            cls_in_dir = RAW_VIDEO_DIR / split / cls
            if not cls_in_dir.is_dir():
                continue
                
            videos = sorted(p for p in cls_in_dir.iterdir() if p.is_file() and p.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"})
            if MAX_VIDEOS_PER_CLASS > 0:
                videos = videos[:MAX_VIDEOS_PER_CLASS]
            
            print(f"Processing {split}/{cls} ({len(videos)} clips)...", flush=True)
            
            for idx, vf in enumerate(videos, start=1):
                if any(cls_out_dir.glob(f"{vf.stem}_*.npy")):
                    existing = sorted(cls_out_dir.glob(f"{vf.stem}_*.npy"))
                    for seq_path in existing:
                        records.append({
                            "filename": f"{split}/{cls}/{seq_path.name}",
                            "label": cls,
                            "split": split
                        })
                    per_class_count[cls] += len(existing)
                    total_sequences += len(existing)
                    print(
                        f"  [{idx:04d}/{len(videos):04d}] {split}/{cls}/{vf.name}: "
                        f"SKIP existing={len(existing)} total={total_sequences}",
                        flush=True,
                    )
                    continue

                started = time.perf_counter()
                sequences, total_frames_read, valid_frames = extract_sequences_from_video(vf)
                elapsed = time.perf_counter() - started
                print(
                    f"  [{idx:04d}/{len(videos):04d}] {split}/{cls}/{vf.name}: "
                    f"frames={total_frames_read} valid={valid_frames} "
                    f"seqs={len(sequences)} time={elapsed:.1f}s total={total_sequences + len(sequences)}",
                    flush=True,
                )
                if not sequences:
                    continue
                    
                for i, seq in enumerate(sequences):
                    seq_name = f"{vf.stem}_{i:03d}.npy"
                    seq_path = cls_out_dir / seq_name
                    np.save(str(seq_path), seq)
                    
                    records.append({
                        "filename": f"{split}/{cls}/{seq_name}",
                        "label": cls,
                        "split": split
                    })
                    
                per_class_count[cls] += len(sequences)
                total_sequences += len(sequences)

    if partial_run:
        print("Partial diagnostic run: labels.csv was not rewritten.", flush=True)
    else:
        # Save labels.csv
        with open(LABELS_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["filename", "label", "split"])
            writer.writeheader()
            writer.writerows(records)

    print("=" * 55)
    print("Dataset extraction complete")
    print(f"Total sequences saved: {total_sequences}")
    print("Sequences per class:")
    for cls in CLASSES:
        count = per_class_count[cls]
        status = "OK" if count >= 30 else "LOW (need 30+)"
        print(f"  {cls:<12}: {count:>4} {status}")
    print(f"\nLabels CSV: {LABELS_CSV}")
    print("=" * 55)

    return 0


if __name__ == "__main__":
    sys.exit(main())

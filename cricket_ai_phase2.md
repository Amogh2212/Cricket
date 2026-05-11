# Cricket AI — Phase 2: Data Collection & Dataset Building

> **Goal:** Build a clean, labelled dataset of cricket shot keypoint sequences ready to train an LSTM classifier.  
> **Duration:** 1–2 weeks  
> **Difficulty:** Beginner–Intermediate  
> **Prerequisite:** Phase 1 complete — skeleton detection working, batting videos saved in `data/raw_videos/`

---

## Table of Contents

1. [What You Will Build](#1-what-you-will-build)
2. [Core Concepts — Sequences, Labels, and Arrays](#2-core-concepts--sequences-labels-and-arrays)
3. [Updated Project Folder Structure](#3-updated-project-folder-structure)
4. [Step 1 — Audit Your Phase 1 Videos](#4-step-1--audit-your-phase-1-videos)
5. [Step 2 — Extract Keypoint Sequences from Videos](#5-step-2--extract-keypoint-sequences-from-videos)
6. [Step 3 — Live Keypoint Recorder (Alternative Method)](#6-step-3--live-keypoint-recorder-alternative-method)
7. [Step 4 — Inspect and Visualise Your Data](#7-step-4--inspect-and-visualise-your-data)
8. [Step 5 — Clean and Filter Bad Samples](#8-step-5--clean-and-filter-bad-samples)
9. [Step 6 — Data Augmentation](#9-step-6--data-augmentation)
10. [Step 7 — Build Train / Validation / Test Split](#10-step-7--build-train--validation--test-split)
11. [Step 8 — Generate the Dataset Summary Report](#11-step-8--generate-the-dataset-summary-report)
12. [Understanding Your Data Shape](#12-understanding-your-data-shape)
13. [Data Quality Guidelines](#13-data-quality-guidelines)
14. [Troubleshooting](#14-troubleshooting)
15. [Phase 2 Checklist](#15-phase-2-checklist)
16. [What Comes Next — Phase 3 Preview](#16-what-comes-next--phase-3-preview)

---

## 1. What You Will Build

By the end of Phase 2 you will have:

- A structured `data/sequences/` folder containing hundreds of `.npy` files
- Each file is one cricket shot — a sequence of 30 frames × 132 keypoint values
- A `labels.csv` mapping each file to its shot type label
- A `dataset_summary.csv` showing counts, balance, and quality stats per shot type
- A train / validation / test split (70 / 15 / 15) saved as separate `.npy` arrays
- Visualisation plots showing your dataset distribution and sample keypoint trajectories

This dataset is the **most important artifact in the entire project.** The quality of your Phase 3 model depends entirely on the quality of the data you build here. Garbage in, garbage out — always.

---

## 2. Core Concepts — Sequences, Labels, and Arrays

### Why sequences, not single frames?

A cover drive and a pull shot might look identical at frame 15 of the swing — both have arms raised and body leaning. What distinguishes them is the **motion over time**: how the wrists travel, where the weight shifts, which way the hips rotate. This temporal information lives in a **sequence of frames**.

Your classifier in Phase 3 will be an LSTM (Long Short-Term Memory network) — a model designed specifically to learn patterns in sequences. So your data must be shaped as sequences, not single frames.

```
Single frame approach  →  shape (132,)       — loses all motion info
Sequence approach      →  shape (30, 132)    — captures the full swing
```

### What is a sequence?

A sequence is a fixed-length window of consecutive frames extracted from your batting video. You will use **30 frames** (approximately 1 second of video at 30 fps) as the default window size.

```
Video clip (90 frames):
Frame:  1  2  3  4  5 ... 30 | 31 32 33 ... 60 | 61 62 ... 90
        ──── Sequence 1 ────    ──── Sequence 2 ──   Seq 3 (partial)
```

You extract multiple non-overlapping (or slightly overlapping) sequences from each video clip. Each sequence becomes one training sample.

### What is a label?

A label is a string identifying which shot was played — `cover_drive`, `pull_shot`, `sweep`, etc. During training these strings are converted to integers (0, 1, 2 …) using a `LabelEncoder`. The mapping is saved so you can decode predictions back to shot names later.

### NumPy `.npy` files

Each sequence is saved as a `.npy` file — a binary NumPy array file. They are:

- Fast to load (much faster than CSV)
- Compact (binary format)
- Directly loadable by PyTorch and TensorFlow

```python
# Saving
np.save("data/sequences/cover_drive_001.npy", sequence_array)

# Loading
sequence = np.load("data/sequences/cover_drive_001.npy")
print(sequence.shape)   # → (30, 132)
```

---

## 3. Updated Project Folder Structure

Your project should now look like this. Create any missing folders.

```
cricket-ai/
│
├── phase1_pose/                    ← Phase 1 scripts (complete)
│   ├── test_webcam.py
│   ├── pose_live.py
│   ├── pose_keypoints.py
│   ├── record_batting.py
│   └── visualise_frame.py
│
├── phase2_data/                    ← NEW — Phase 2 scripts
│   ├── audit_videos.py             ← Step 1: check video quality
│   ├── extract_sequences.py        ← Step 2: videos → .npy sequences
│   ├── live_recorder.py            ← Step 3: record keypoints live
│   ├── inspect_data.py             ← Step 4: visualise samples
│   ├── clean_data.py               ← Step 5: remove bad samples
│   ├── augment_data.py             ← Step 6: expand dataset
│   ├── build_split.py              ← Step 7: train/val/test split
│   └── dataset_summary.py          ← Step 8: summary report
│
├── data/
│   ├── raw_videos/                 ← Phase 1 output (your .mp4 files)
│   │   ├── cover_drive_20241001.mp4
│   │   ├── pull_shot_20241001.mp4
│   │   └── ...
│   ├── sequences/                  ← NEW — labelled .npy sequences
│   │   ├── cover_drive_001.npy
│   │   ├── cover_drive_002.npy
│   │   └── ...
│   ├── splits/                     ← NEW — train/val/test arrays
│   │   ├── X_train.npy
│   │   ├── y_train.npy
│   │   ├── X_val.npy
│   │   ├── y_val.npy
│   │   ├── X_test.npy
│   │   └── y_test.npy
│   ├── labels.csv                  ← NEW — filename → label mapping
│   ├── label_map.json              ← NEW — label string → integer
│   └── dataset_summary.csv         ← NEW — quality report
│
├── models/                         ← Phase 3 will fill this
├── requirements.txt
└── README.md
```

Create new directories:

```bash
mkdir phase2_data
mkdir data/sequences data/splits
```

---

## 4. Step 1 — Audit Your Phase 1 Videos

Before extracting data, check every video for quality issues. A bad video produces bad training samples that silently hurt model accuracy.

Create `phase2_data/audit_videos.py`:

```python
import cv2
import mediapipe as mp
import os
import json
from pathlib import Path

mp_pose = mp.solutions.pose

RAW_VIDEO_DIR = "data/raw_videos"
AUDIT_REPORT  = "data/video_audit.json"

# Detection threshold — reject sequences below this
MIN_DETECTION_RATE = 0.80   # At least 80% of frames must have a detected pose

def audit_video(video_path: str) -> dict:
    """
    Analyse a video and return quality metrics.
    Returns a dict with:
      - total_frames
      - detected_frames (frames where MediaPipe found a pose)
      - detection_rate  (detected / total)
      - avg_visibility  (mean landmark visibility score)
      - fps
      - duration_sec
      - usable_sequences (how many 30-frame sequences can be extracted)
      - verdict: 'good' | 'poor' | 'unusable'
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": f"Cannot open {video_path}"}

    total_frames    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps             = cap.get(cv2.CAP_PROP_FPS) or 30
    duration_sec    = total_frames / fps
    detected_frames = 0
    visibility_sum  = 0.0
    visibility_count= 0

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results.pose_landmarks:
                detected_frames += 1
                for lm in results.pose_landmarks.landmark:
                    visibility_sum   += lm.visibility
                    visibility_count += 1

    cap.release()

    detection_rate    = detected_frames / max(total_frames, 1)
    avg_visibility    = visibility_sum / max(visibility_count, 1)
    usable_sequences  = detected_frames // 30

    if detection_rate >= MIN_DETECTION_RATE and usable_sequences >= 3:
        verdict = "good"
    elif detection_rate >= 0.5 and usable_sequences >= 1:
        verdict = "poor"
    else:
        verdict = "unusable"

    return {
        "file":              os.path.basename(video_path),
        "total_frames":      total_frames,
        "detected_frames":   detected_frames,
        "detection_rate":    round(detection_rate, 3),
        "avg_visibility":    round(avg_visibility, 3),
        "fps":               round(fps, 1),
        "duration_sec":      round(duration_sec, 2),
        "usable_sequences":  usable_sequences,
        "verdict":           verdict
    }


def main():
    video_files = list(Path(RAW_VIDEO_DIR).glob("*.mp4"))

    if not video_files:
        print(f"No .mp4 files found in {RAW_VIDEO_DIR}")
        print("Go back to Phase 1 and record your batting videos first.")
        return

    print(f"Auditing {len(video_files)} videos...\n")
    print(f"{'File':<40} {'Frames':>7} {'Detect%':>8} {'Visibility':>10} {'Sequences':>10} {'Verdict':>10}")
    print("-" * 90)

    results = []
    good_count     = 0
    poor_count     = 0
    unusable_count = 0

    for vf in sorted(video_files):
        metrics = audit_video(str(vf))
        results.append(metrics)

        if "error" in metrics:
            print(f"{metrics['file']:<40}  ERROR: {metrics['error']}")
            continue

        verdict_color = {"good": "✅", "poor": "⚠️", "unusable": "❌"}.get(metrics["verdict"], "")
        print(
            f"{metrics['file']:<40} "
            f"{metrics['total_frames']:>7} "
            f"{metrics['detection_rate']*100:>7.1f}% "
            f"{metrics['avg_visibility']:>10.3f} "
            f"{metrics['usable_sequences']:>10} "
            f"  {verdict_color} {metrics['verdict']}"
        )

        if   metrics["verdict"] == "good":     good_count     += 1
        elif metrics["verdict"] == "poor":     poor_count     += 1
        elif metrics["verdict"] == "unusable": unusable_count += 1

    # Save report
    with open(AUDIT_REPORT, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'─'*90}")
    print(f"Summary: {good_count} good  |  {poor_count} poor  |  {unusable_count} unusable")
    print(f"Report saved: {AUDIT_REPORT}")

    if unusable_count > 0:
        print(f"\n⚠️  Re-record the {unusable_count} unusable video(s) with better lighting and full-body framing.")

if __name__ == "__main__":
    main()
```

Run it:

```bash
python phase2_data/audit_videos.py
```

**Interpret the output:**

| Verdict | Detection rate | Action |
|---|---|---|
| ✅ good | ≥ 80% | Use as-is |
| ⚠️ poor | 50–79% | Improve lighting, re-record if possible |
| ❌ unusable | < 50% | Re-record — do not use |

**Common reasons for low detection rate:**

- Body partially out of frame (especially feet)
- Poor lighting / shadows on body
- Baggy or loose clothing confusing the model
- Camera too close — model needs to see from head to ankle

---

## 5. Step 2 — Extract Keypoint Sequences from Videos

This is the core data pipeline script. It reads every video, runs MediaPipe frame-by-frame, and extracts fixed-length sequences of keypoint arrays.

Create `phase2_data/extract_sequences.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import json
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────
RAW_VIDEO_DIR  = "data/raw_videos"
SEQUENCE_DIR   = "data/sequences"
LABELS_CSV     = "data/labels.csv"
LABEL_MAP_FILE = "data/label_map.json"

SEQUENCE_LENGTH = 30    # frames per sequence
OVERLAP         = 10    # frames of overlap between consecutive sequences
                        # 0 = non-overlapping, 10 = moderate augmentation
MIN_VISIBILITY  = 0.5   # reject frames where key joints are below this
os.makedirs(SEQUENCE_DIR, exist_ok=True)

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# ── Helper: infer label from filename ────────────────────────────────────────
def label_from_filename(filename: str) -> str:
    """
    Expects filenames like: cover_drive_20241001_143200.mp4
    Returns the label: 'cover_drive'
    Supported labels are defined in VALID_LABELS below.
    """
    VALID_LABELS = [
        "cover_drive", "pull_shot", "straight_drive",
        "sweep", "cut_shot", "flick", "defend", "leave"
    ]
    stem = Path(filename).stem.lower()
    for label in VALID_LABELS:
        if stem.startswith(label):
            return label
    raise ValueError(f"Cannot determine label from filename: {filename}\n"
                     f"Filename must start with one of: {VALID_LABELS}")


# ── Helper: extract keypoints from a single frame ────────────────────────────
def extract_keypoints(results) -> np.ndarray:
    """
    Returns a (132,) array: [x0,y0,z0,vis0, x1,..., x32,y32,z32,vis32]
    Returns None if pose not detected or key joints not visible.
    """
    if not results.pose_landmarks:
        return None

    landmarks = results.pose_landmarks.landmark

    # Check that critical cricket joints are visible
    CRITICAL_JOINTS = [
        mp_pose.PoseLandmark.LEFT_WRIST.value,
        mp_pose.PoseLandmark.RIGHT_WRIST.value,
        mp_pose.PoseLandmark.LEFT_SHOULDER.value,
        mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
        mp_pose.PoseLandmark.LEFT_HIP.value,
        mp_pose.PoseLandmark.RIGHT_HIP.value,
    ]
    for joint_idx in CRITICAL_JOINTS:
        if landmarks[joint_idx].visibility < MIN_VISIBILITY:
            return None

    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks]
    ).flatten()


# ── Helper: extract sequences from one video ─────────────────────────────────
def extract_sequences_from_video(video_path: str, label: str) -> list:
    """
    Extracts all valid keypoint sequences from a video.
    Returns a list of numpy arrays, each shape (SEQUENCE_LENGTH, 132).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠️  Cannot open: {video_path}")
        return []

    all_keypoints = []   # raw keypoints for every detected frame

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = pose.process(rgb)
            rgb.flags.writeable = True

            kp = extract_keypoints(results)
            if kp is not None:
                all_keypoints.append(kp)

    cap.release()

    if len(all_keypoints) < SEQUENCE_LENGTH:
        print(f"  ⚠️  Only {len(all_keypoints)} valid frames — need {SEQUENCE_LENGTH}. Skipping.")
        return []

    # Slide a window over the collected frames
    sequences = []
    step = SEQUENCE_LENGTH - OVERLAP
    for start in range(0, len(all_keypoints) - SEQUENCE_LENGTH + 1, step):
        end  = start + SEQUENCE_LENGTH
        seq  = np.array(all_keypoints[start:end])    # shape: (30, 132)
        sequences.append(seq)

    return sequences


# ── Main pipeline ─────────────────────────────────────────────────────────────
def main():
    video_files = sorted(Path(RAW_VIDEO_DIR).glob("*.mp4"))

    if not video_files:
        print(f"No .mp4 files in {RAW_VIDEO_DIR}. Run Phase 1 recording first.")
        return

    label_set      = set()
    records        = []          # (filename, label) for labels.csv
    total_sequences = 0
    per_label_count = {}

    print(f"Processing {len(video_files)} videos...\n")

    for vf in video_files:
        try:
            label = label_from_filename(vf.name)
        except ValueError as e:
            print(f"  SKIP: {e}")
            continue

        label_set.add(label)
        print(f"  [{label}]  {vf.name}")

        sequences = extract_sequences_from_video(str(vf), label)

        if not sequences:
            print(f"    → No sequences extracted\n")
            continue

        # Save each sequence as a .npy file
        count_before = per_label_count.get(label, 0)
        for i, seq in enumerate(sequences):
            seq_id   = count_before + i + 1
            filename = f"{label}_{seq_id:04d}.npy"
            filepath = os.path.join(SEQUENCE_DIR, filename)
            np.save(filepath, seq)
            records.append({"filename": filename, "label": label})

        per_label_count[label] = count_before + len(sequences)
        total_sequences += len(sequences)
        print(f"    → Extracted {len(sequences)} sequences  "
              f"(total for {label}: {per_label_count[label]})\n")

    # ── Save labels.csv ───────────────────────────────────────────────────────
    with open(LABELS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(records)

    # ── Save label_map.json ───────────────────────────────────────────────────
    sorted_labels = sorted(label_set)
    label_map     = {label: idx for idx, label in enumerate(sorted_labels)}
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump(label_map, f, indent=2)

    # ── Final report ──────────────────────────────────────────────────────────
    print("═" * 55)
    print(f"  Dataset extraction complete")
    print(f"  Total sequences saved: {total_sequences}")
    print(f"  Sequence shape:        ({SEQUENCE_LENGTH}, 132)")
    print(f"  Sequences per label:")
    for label, count in sorted(per_label_count.items()):
        bar   = "█" * (count // 2)
        status = "✅" if count >= 50 else "⚠️  (need 50+)"
        print(f"    {label:<20} {count:>4}  {bar}  {status}")
    print(f"\n  Labels CSV:   {LABELS_CSV}")
    print(f"  Label map:    {LABEL_MAP_FILE}")
    print("═" * 55)


if __name__ == "__main__":
    main()
```

Run it:

```bash
python phase2_data/extract_sequences.py
```

### How the sliding window works

```
All detected frames from video:  [f1][f2][f3]...[f90]

SEQUENCE_LENGTH = 30, OVERLAP = 10  →  step = 20

Sequence 1: frames  1–30
Sequence 2: frames 21–50   (shares 10 frames with seq 1)
Sequence 3: frames 41–70
Sequence 4: frames 61–90
```

Overlap is a simple form of data augmentation — it gives you more samples from the same video. Set `OVERLAP = 0` for stricter non-overlapping sequences, or `OVERLAP = 20` for aggressive augmentation when data is scarce.

---

## 6. Step 3 — Live Keypoint Recorder (Alternative Method)

If your video extraction gives too few samples, or you want to record data directly as keypoint arrays (skipping the video step), use this live recorder. It is faster and gives you more control.

Create `phase2_data/live_recorder.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import os
import json
import time
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
SEQUENCE_DIR    = "data/sequences"
LABEL_MAP_FILE  = "data/label_map.json"
SEQUENCE_LENGTH = 30
COUNTDOWN_SEC   = 3    # Seconds to get ready before recording starts

SHOT_LABELS = [
    "cover_drive", "pull_shot", "straight_drive",
    "sweep", "cut_shot", "flick", "defend", "leave"
]

os.makedirs(SEQUENCE_DIR, exist_ok=True)

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


def count_existing_sequences(label: str) -> int:
    return len(list(Path(SEQUENCE_DIR).glob(f"{label}_*.npy")))


def save_sequence(sequence: list, label: str) -> str:
    seq_id   = count_existing_sequences(label) + 1
    filename = f"{label}_{seq_id:04d}.npy"
    filepath = os.path.join(SEQUENCE_DIR, filename)
    np.save(filepath, np.array(sequence))
    return filename


def extract_keypoints(results) -> np.ndarray:
    if results.pose_landmarks:
        return np.array(
            [[lm.x, lm.y, lm.z, lm.visibility]
             for lm in results.pose_landmarks.landmark]
        ).flatten()
    return np.zeros(33 * 4)


def draw_hud(frame, label, mode, buffer_len, recorded_count, countdown=None):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cv2.putText(frame, f"Shot: {label}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"Recorded: {recorded_count} sequences", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    if countdown is not None:
        text = f"Get ready... {countdown}"
        cv2.putText(frame, text, (w // 2 - 120, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 3)
    elif mode == "recording":
        progress = int((buffer_len / SEQUENCE_LENGTH) * (w - 20))
        cv2.rectangle(frame, (10, h - 25), (w - 10, h - 10), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, h - 25), (10 + progress, h - 10), (0, 100, 255), -1)
        cv2.putText(frame, f"Recording: {buffer_len}/{SEQUENCE_LENGTH}",
                    (w // 2 - 100, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 100, 255), 2)
    else:
        cv2.putText(frame, "SPACE = record  |  N = next shot  |  Q = quit",
                    (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)


def main():
    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    label_idx = 0

    print("\nLive Keypoint Recorder")
    print("Controls: SPACE = start recording, N = next shot type, Q = quit\n")
    for i, lbl in enumerate(SHOT_LABELS):
        count = count_existing_sequences(lbl)
        status = "✅" if count >= 50 else f"need {50 - count} more"
        print(f"  {i+1}. {lbl:<20}  {count:>3} sequences  {status}")
    print()

    mode           = "idle"    # 'idle' | 'countdown' | 'recording'
    buffer         = []
    countdown_end  = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
            )

        current_label    = SHOT_LABELS[label_idx]
        recorded_count   = count_existing_sequences(current_label)
        countdown_remain = None

        if mode == "countdown":
            remaining = countdown_end - time.time()
            if remaining <= 0:
                mode   = "recording"
                buffer = []
            else:
                countdown_remain = int(remaining) + 1

        elif mode == "recording":
            kp = extract_keypoints(results)
            buffer.append(kp)

            if len(buffer) >= SEQUENCE_LENGTH:
                filename = save_sequence(buffer, current_label)
                print(f"  Saved: {filename}  "
                      f"(total {current_label}: {count_existing_sequences(current_label)})")
                mode   = "idle"
                buffer = []

        draw_hud(frame, current_label, mode, len(buffer),
                 recorded_count, countdown_remain)

        cv2.imshow("Cricket AI — Live Recorder", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' ') and mode == "idle":
            mode         = "countdown"
            countdown_end = time.time() + COUNTDOWN_SEC
            print(f"Get ready to play: {current_label}")

        elif key == ord('n'):
            label_idx = (label_idx + 1) % len(SHOT_LABELS)
            mode      = "idle"
            buffer    = []
            print(f"\nSwitched to: {SHOT_LABELS[label_idx]}")

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    # Save updated label map
    all_labels = sorted(set(
        Path(f).stem.rsplit("_", 1)[0]
        for f in Path(SEQUENCE_DIR).glob("*.npy")
    ))
    label_map = {lbl: idx for idx, lbl in enumerate(all_labels)}
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump(label_map, f, indent=2)

    print("\nSession complete. Label map saved.")
    print("\nFinal counts:")
    for lbl in SHOT_LABELS:
        c      = count_existing_sequences(lbl)
        status = "✅" if c >= 50 else f"⚠️  need {50-c} more"
        print(f"  {lbl:<20}  {c:>3}  {status}")


if __name__ == "__main__":
    main()
```

Run it:

```bash
python phase2_data/live_recorder.py
```

**How to use it:**

1. The terminal shows your current counts per shot type
2. The window shows your live skeleton
3. Press `SPACE` → 3-second countdown → bat the shot → sequence auto-saves
4. Press `N` → switch to the next shot type
5. Keep going until all shot types have 50+ sequences

---

## 7. Step 4 — Inspect and Visualise Your Data

Before training anything, look at your data. Plotting reveals problems invisible in raw numbers — sequences with flat lines (no movement), noisy outliers, or mislabeled shots.

Create `phase2_data/inspect_data.py`:

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import csv
import os
from pathlib import Path
from collections import Counter

SEQUENCE_DIR = "data/sequences"
LABELS_CSV   = "data/labels.csv"
OUTPUT_DIR   = "data/plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Key joint indices in the flattened array (each joint occupies 4 values: x,y,z,vis)
JOINT_NAMES = {
    "left_wrist":     15,
    "right_wrist":    16,
    "left_shoulder":  11,
    "right_shoulder": 12,
    "left_hip":       23,
    "right_hip":      24,
}


def load_labels() -> dict:
    """Returns {filename: label}"""
    mapping = {}
    with open(LABELS_CSV) as f:
        for row in csv.DictReader(f):
            mapping[row["filename"]] = row["label"]
    return mapping


def plot_class_distribution(label_counts: Counter):
    """Bar chart of how many sequences per shot type."""
    fig, ax = plt.subplots(figsize=(10, 5))
    labels  = list(label_counts.keys())
    counts  = list(label_counts.values())
    colors  = ["#2196F3" if c >= 50 else "#FF5722" for c in counts]
    bars    = ax.bar(labels, counts, color=colors)

    ax.axhline(50, color="green", linestyle="--", linewidth=1.5, label="Target (50)")
    ax.set_title("Dataset Distribution — Sequences per Shot Type", fontsize=14)
    ax.set_ylabel("Number of sequences")
    ax.set_xlabel("Shot type")
    plt.xticks(rotation=30, ha="right")

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                str(count), ha="center", fontsize=10)

    ax.legend()
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/class_distribution.png"
    plt.savefig(path, dpi=150)
    print(f"  Saved: {path}")
    plt.show()


def plot_keypoint_trajectory(seq: np.ndarray, label: str, filename: str):
    """
    Plot X and Y coordinates of key joints over 30 frames.
    Each line = one joint. Should show smooth curved motion for a real shot.
    Flat lines = no movement = bad sample.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    frames    = range(seq.shape[0])

    for joint_name, joint_idx in JOINT_NAMES.items():
        x_vals = seq[:, joint_idx * 4]       # x coordinate
        y_vals = seq[:, joint_idx * 4 + 1]   # y coordinate
        axes[0].plot(frames, x_vals, label=joint_name, linewidth=1.5)
        axes[1].plot(frames, y_vals, label=joint_name, linewidth=1.5)

    axes[0].set_title(f"X-coordinates over time — {label} — {filename}", fontsize=12)
    axes[0].set_ylabel("X (normalised)")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Y-coordinates over time")
    axes[1].set_ylabel("Y (normalised)")
    axes[1].set_xlabel("Frame")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    safe_name = filename.replace(".npy", "")
    path      = f"{OUTPUT_DIR}/trajectory_{safe_name}.png"
    plt.savefig(path, dpi=150)
    plt.show()


def compute_motion_score(seq: np.ndarray) -> float:
    """
    Measure how much movement there is in the sequence.
    Returns mean frame-to-frame change across all keypoints.
    Very low score → flat / static sequence → likely bad sample.
    """
    diffs = np.diff(seq, axis=0)     # shape: (29, 132)
    return float(np.mean(np.abs(diffs)))


def main():
    mapping = load_labels()

    label_counts  = Counter(mapping.values())
    motion_scores = {}

    print("Loading sequences and computing motion scores...\n")

    for filename, label in mapping.items():
        filepath = os.path.join(SEQUENCE_DIR, filename)
        if not os.path.exists(filepath):
            continue
        seq = np.load(filepath)
        motion_scores[filename] = compute_motion_score(seq)

    # ── Class distribution ────────────────────────────────────────────────────
    print("1. Class distribution:")
    for label, count in sorted(label_counts.items()):
        status = "✅" if count >= 50 else f"⚠️  need {50 - count} more"
        print(f"   {label:<20}  {count:>4}  {status}")
    print()
    plot_class_distribution(label_counts)

    # ── Motion score distribution ─────────────────────────────────────────────
    scores = list(motion_scores.values())
    print(f"2. Motion score stats:")
    print(f"   Mean:    {np.mean(scores):.5f}")
    print(f"   Min:     {np.min(scores):.5f}")
    print(f"   Max:     {np.max(scores):.5f}")
    print(f"   Std dev: {np.std(scores):.5f}")

    LOW_MOTION_THRESHOLD = np.mean(scores) - 2 * np.std(scores)
    low_motion = [(f, s) for f, s in motion_scores.items() if s < LOW_MOTION_THRESHOLD]
    print(f"\n   Potentially static sequences (motion < {LOW_MOTION_THRESHOLD:.5f}): {len(low_motion)}")
    for fname, score in low_motion[:10]:
        print(f"     {fname:<40}  score={score:.5f}")
    print()

    # ── Sample trajectory plots ───────────────────────────────────────────────
    print("3. Plotting sample trajectories for each shot type...")
    plotted = set()
    for filename, label in mapping.items():
        if label in plotted:
            continue
        filepath = os.path.join(SEQUENCE_DIR, filename)
        if not os.path.exists(filepath):
            continue
        seq = np.load(filepath)
        plot_keypoint_trajectory(seq, label, filename)
        plotted.add(label)

    print(f"\nAll plots saved to: {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
```

Install matplotlib if needed:

```bash
pip install matplotlib
```

Run it:

```bash
python phase2_data/inspect_data.py
```

**What to look for in the trajectory plots:**

| Pattern | Meaning | Action |
|---|---|---|
| Smooth curves with clear arc | Good swing, joints moving naturally | Keep |
| Flat horizontal lines | No movement — static frame or missed detection | Delete |
| Sudden spike then flat | Partial swing, truncated | Delete |
| Wild oscillating noise | MediaPipe tracking loss mid-sequence | Delete |
| Clear difference between shot types | Your data is discriminative | 

---

## 8. Step 5 — Clean and Filter Bad Samples

Remove sequences that are too static, too noisy, or have poor visibility — these hurt model accuracy.

Create `phase2_data/clean_data.py`:

```python
import numpy as np
import csv
import os
from pathlib import Path

SEQUENCE_DIR   = "data/sequences"
LABELS_CSV     = "data/labels.csv"
BACKUP_DIR     = "data/sequences_backup"

# Thresholds — adjust based on inspect_data.py output
MIN_MOTION_SCORE    = 0.002   # Below this = too static
MAX_MOTION_SCORE    = 0.08    # Above this = too noisy/jumpy
MIN_AVG_VISIBILITY  = 0.60    # Below this = joints poorly detected

os.makedirs(BACKUP_DIR, exist_ok=True)


def compute_motion_score(seq: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(seq, axis=0))))


def compute_avg_visibility(seq: np.ndarray) -> float:
    # Visibility values are at index 3, 7, 11, ... (every 4th value starting at 3)
    vis_values = seq[:, 3::4]
    return float(np.mean(vis_values))


def audit_sequence(seq: np.ndarray) -> tuple[bool, str]:
    """
    Returns (is_valid, reason_if_invalid).
    """
    if seq.shape != (30, 132):
        return False, f"Wrong shape: {seq.shape}"

    if np.any(np.isnan(seq)) or np.any(np.isinf(seq)):
        return False, "Contains NaN or Inf values"

    motion = compute_motion_score(seq)
    if motion < MIN_MOTION_SCORE:
        return False, f"Too static (motion={motion:.5f} < {MIN_MOTION_SCORE})"
    if motion > MAX_MOTION_SCORE:
        return False, f"Too noisy (motion={motion:.5f} > {MAX_MOTION_SCORE})"

    visibility = compute_avg_visibility(seq)
    if visibility < MIN_AVG_VISIBILITY:
        return False, f"Poor visibility (avg_vis={visibility:.3f} < {MIN_AVG_VISIBILITY})"

    return True, "ok"


def main():
    with open(LABELS_CSV) as f:
        records = list(csv.DictReader(f))

    removed      = []
    kept         = []
    total        = len(records)

    print(f"Cleaning {total} sequences...\n")

    for row in records:
        filename = row["filename"]
        label    = row["label"]
        filepath = os.path.join(SEQUENCE_DIR, filename)

        if not os.path.exists(filepath):
            print(f"  MISSING: {filename}")
            continue

        seq = np.load(filepath)
        valid, reason = audit_sequence(seq)

        if valid:
            kept.append(row)
        else:
            # Backup then delete
            backup_path = os.path.join(BACKUP_DIR, filename)
            os.rename(filepath, backup_path)
            removed.append((filename, label, reason))
            print(f"  REMOVED [{label}] {filename}  →  {reason}")

    # Rewrite labels.csv with only kept records
    with open(LABELS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writeheader()
        writer.writerows(kept)

    print(f"\n{'─'*60}")
    print(f"  Before: {total} sequences")
    print(f"  Kept:   {len(kept)}")
    print(f"  Removed:{len(removed)} (backed up to {BACKUP_DIR}/)")
    print(f"\n  Removed by reason:")

    from collections import Counter
    reasons = Counter(r[2].split(" (")[0] for r in removed)
    for reason, count in reasons.most_common():
        print(f"    {reason:<40}  {count}")


if __name__ == "__main__":
    main()
```

Run it:

```bash
python phase2_data/clean_data.py
```

> **Important:** Removed sequences are only **moved** to `data/sequences_backup/` — not permanently deleted. You can recover them if you set thresholds too aggressively.

---

## 9. Step 6 — Data Augmentation

Augmentation artificially expands your dataset by applying transformations that preserve the shot's identity but change superficial details. This prevents overfitting and makes the model more robust.

Create `phase2_data/augment_data.py`:

```python
import numpy as np
import csv
import os
from pathlib import Path

SEQUENCE_DIR = "data/sequences"
LABELS_CSV   = "data/labels.csv"


def load_records() -> list:
    with open(LABELS_CSV) as f:
        return list(csv.DictReader(f))


def save_record(seq: np.ndarray, label: str, suffix: str) -> str:
    """Save augmented sequence, returns filename."""
    count = len(list(Path(SEQUENCE_DIR).glob(f"{label}_*.npy")))
    filename = f"{label}_{count + 1:04d}.npy"
    np.save(os.path.join(SEQUENCE_DIR, filename), seq)
    return filename


# ── Augmentation functions ────────────────────────────────────────────────────

def augment_mirror(seq: np.ndarray) -> np.ndarray:
    """
    Horizontally flip the sequence by mirroring x-coordinates.
    Simulates a left-handed batter from right-handed recordings.
    x_new = 1.0 - x_old
    """
    aug = seq.copy()
    # X values are at index 0, 4, 8, ... (every 4th starting at 0)
    aug[:, 0::4] = 1.0 - aug[:, 0::4]
    return aug


def augment_time_warp(seq: np.ndarray, speed_factor: float = None) -> np.ndarray:
    """
    Stretch or compress the sequence in time to simulate different swing speeds.
    speed_factor < 1.0 → slower swing
    speed_factor > 1.0 → faster swing
    """
    if speed_factor is None:
        speed_factor = np.random.uniform(0.8, 1.2)

    n_frames    = seq.shape[0]
    new_length  = int(n_frames * speed_factor)
    new_length  = max(5, new_length)   # safety floor

    # Resample
    old_indices = np.linspace(0, n_frames - 1, new_length)
    new_seq     = np.zeros_like(seq)
    for i in range(n_frames):
        t   = i / (n_frames - 1) * (new_length - 1)
        lo  = int(t)
        hi  = min(lo + 1, new_length - 1)
        alpha = t - lo
        new_seq[i] = (1 - alpha) * seq[min(lo, new_length-1)] + alpha * seq[hi]
    return new_seq


def augment_jitter(seq: np.ndarray, sigma: float = 0.005) -> np.ndarray:
    """
    Add small Gaussian noise to all coordinates.
    Simulates slight detection noise and body position variation.
    """
    aug  = seq.copy()
    noise = np.random.normal(0, sigma, seq.shape)
    # Only add noise to x, y, z (not visibility values)
    mask = np.zeros(seq.shape[1], dtype=bool)
    mask[0::4] = True   # x
    mask[1::4] = True   # y
    mask[2::4] = True   # z
    aug[:, mask] += noise[:, mask]
    return np.clip(aug, 0.0, 1.0)


def augment_scale(seq: np.ndarray, scale_range=(0.90, 1.10)) -> np.ndarray:
    """
    Scale x and y coordinates around the body centre.
    Simulates the player standing at different distances from camera.
    """
    aug     = seq.copy()
    scale   = np.random.uniform(*scale_range)
    centre_x = np.mean(aug[:, 0::4])
    centre_y = np.mean(aug[:, 1::4])
    aug[:, 0::4] = centre_x + (aug[:, 0::4] - centre_x) * scale
    aug[:, 1::4] = centre_y + (aug[:, 1::4] - centre_y) * scale
    return np.clip(aug, 0.0, 1.0)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    records      = load_records()
    new_records  = []
    total_added  = 0

    print(f"Augmenting {len(records)} sequences...\n")

    for row in records:
        filepath = os.path.join(SEQUENCE_DIR, row["filename"])
        if not os.path.exists(filepath):
            continue

        seq   = np.load(filepath)
        label = row["label"]

        augmentations = [
            (augment_mirror(seq),     "mirror"),
            (augment_jitter(seq),     "jitter"),
            (augment_scale(seq),      "scale"),
            (augment_time_warp(seq),  "timewarp"),
        ]

        for aug_seq, aug_name in augmentations:
            fname = save_record(aug_seq, label, aug_name)
            new_records.append({"filename": fname, "label": label})
            total_added += 1

    # Append to labels.csv
    with open(LABELS_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "label"])
        writer.writerows(new_records)

    print(f"  Added {total_added} augmented sequences")
    print(f"  Total dataset size: {len(records) + total_added} sequences")


if __name__ == "__main__":
    main()
```

Run it:

```bash
python phase2_data/augment_data.py
```

### Augmentation summary

| Technique | What it does | Why it helps |
|---|---|---|
| Mirror | Flip X → simulate left-hand batter | Doubles dataset, adds handedness invariance |
| Jitter | Small noise on coordinates | Robustness to detection noise |
| Scale | Resize around body centre | Works at different camera distances |
| Time warp | Stretch/compress in time | Handles fast and slow swing speeds |

> **Rule:** Only augment training data — never validation or test data. The split script in Step 7 handles this correctly.

---

## 10. Step 7 — Build Train / Validation / Test Split

Split your dataset into three non-overlapping subsets so you can train the model without peeking at test data.

Create `phase2_data/build_split.py`:

```python
import numpy as np
import csv
import json
import os
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

SEQUENCE_DIR   = "data/sequences"
LABELS_CSV     = "data/labels.csv"
LABEL_MAP_FILE = "data/label_map.json"
SPLITS_DIR     = "data/splits"

TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15
TEST_RATIO     = 0.15    # must sum to 1.0

RANDOM_SEED    = 42
SEQUENCE_LEN   = 30

os.makedirs(SPLITS_DIR, exist_ok=True)


def main():
    # ── Load all records ──────────────────────────────────────────────────────
    with open(LABELS_CSV) as f:
        records = list(csv.DictReader(f))

    print(f"Total records in labels.csv: {len(records)}")

    X, y = [], []
    skipped = 0

    for row in records:
        filepath = os.path.join(SEQUENCE_DIR, row["filename"])
        if not os.path.exists(filepath):
            skipped += 1
            continue
        seq = np.load(filepath)
        if seq.shape != (SEQUENCE_LEN, 132):
            skipped += 1
            continue
        X.append(seq)
        y.append(row["label"])

    print(f"Loaded: {len(X)} sequences  |  Skipped: {skipped}")

    X = np.array(X)       # shape: (N, 30, 132)
    y = np.array(y)       # shape: (N,) strings

    # ── Encode labels ─────────────────────────────────────────────────────────
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Save label map
    label_map = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
    with open(LABEL_MAP_FILE, "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"\nLabel map: {label_map}")

    # ── Stratified split ──────────────────────────────────────────────────────
    # Stratified means each split has the same class ratio as the full dataset.
    # This prevents splits where one class is over/under-represented.

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_encoded,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=y_encoded,
        random_state=RANDOM_SEED
    )

    relative_test_size = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=relative_test_size,
        stratify=y_temp,
        random_state=RANDOM_SEED
    )

    # ── Save splits ───────────────────────────────────────────────────────────
    splits = {
        "X_train": X_train, "y_train": y_train,
        "X_val":   X_val,   "y_val":   y_val,
        "X_test":  X_test,  "y_test":  y_test,
    }

    for name, arr in splits.items():
        path = os.path.join(SPLITS_DIR, f"{name}.npy")
        np.save(path, arr)

    # ── Report ────────────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Split complete")
    print(f"  X_train: {X_train.shape}   y_train: {y_train.shape}")
    print(f"  X_val:   {X_val.shape}     y_val:   {y_val.shape}")
    print(f"  X_test:  {X_test.shape}    y_test:  {y_test.shape}")

    print(f"\n  Class distribution per split:")
    for split_name, y_split in [("train", y_train), ("val", y_val), ("test", y_test)]:
        counts = np.bincount(y_split, minlength=len(le.classes_))
        dist   = "  ".join(f"{le.classes_[i]}:{counts[i]}" for i in range(len(le.classes_)))
        print(f"    {split_name:<6}: {dist}")

    print(f"\n  Saved to: {SPLITS_DIR}/")
    print("  Files: X_train.npy  y_train.npy  X_val.npy  y_val.npy  X_test.npy  y_test.npy")


if __name__ == "__main__":
    main()
```

Install scikit-learn:

```bash
pip install scikit-learn
```

Run it:

```bash
python phase2_data/build_split.py
```

### Why stratified splitting matters

Without stratification, random chance might put all your `sweep` samples into training and none into test. Your model would show 100% accuracy on sweep in training but fail completely on it during evaluation. Stratified split guarantees each class appears proportionally in all three subsets.

---

## 11. Step 8 — Generate the Dataset Summary Report

Create a final human-readable report of everything you have built.

Create `phase2_data/dataset_summary.py`:

```python
import numpy as np
import csv
import json
import os
from collections import Counter
from pathlib import Path
import matplotlib.pyplot as plt

SEQUENCE_DIR   = "data/sequences"
LABELS_CSV     = "data/labels.csv"
LABEL_MAP_FILE = "data/label_map.json"
SPLITS_DIR     = "data/splits"
SUMMARY_CSV    = "data/dataset_summary.csv"

def main():
    with open(LABELS_CSV) as f:
        records = list(csv.DictReader(f))

    label_counts = Counter(r["label"] for r in records)

    print("═" * 60)
    print("  CRICKET AI — PHASE 2 DATASET SUMMARY")
    print("═" * 60)
    print(f"\n  Total sequences:    {len(records)}")
    print(f"  Sequence shape:     (30, 132)")
    print(f"  Total values:       {len(records) * 30 * 132:,}")
    print(f"  Sequence classes:   {len(label_counts)}")

    print(f"\n  Per-class counts:")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        bar    = "█" * (count // 3)
        status = "✅" if count >= 50 else "⚠️  low"
        print(f"    {label:<20} {count:>5}  {bar}  {status}")

    # Split info
    print(f"\n  Split sizes:")
    for split in ["train", "val", "test"]:
        path = os.path.join(SPLITS_DIR, f"X_{split}.npy")
        if os.path.exists(path):
            arr = np.load(path)
            print(f"    {split:<8}  {arr.shape[0]:>4} sequences  shape: {arr.shape}")

    # Label map
    if os.path.exists(LABEL_MAP_FILE):
        with open(LABEL_MAP_FILE) as f:
            lmap = json.load(f)
        print(f"\n  Label encoding:")
        for label, idx in sorted(lmap.items(), key=lambda x: x[1]):
            print(f"    {idx}  →  {label}")

    # Save CSV
    with open(SUMMARY_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "count", "status"])
        for label, count in sorted(label_counts.items()):
            writer.writerow([label, count, "ok" if count >= 50 else "low"])

    print(f"\n  Summary saved: {SUMMARY_CSV}")
    print("═" * 60)


if __name__ == "__main__":
    main()
```

Run it:

```bash
python phase2_data/dataset_summary.py
```

---

## 12. Understanding Your Data Shape

After Phase 2, here is exactly what you have and what it means:

```
data/sequences/cover_drive_0001.npy
  └── shape: (30, 132)
        30  = frames (1 second of motion at 30 fps)
       132  = 33 joints × 4 values (x, y, z, visibility)

data/splits/X_train.npy
  └── shape: (N_train, 30, 132)
        N_train ≈ 70% of your total sequences

data/splits/y_train.npy
  └── shape: (N_train,)
        Integer labels: 0, 1, 2, ... (one per sequence)

data/label_map.json
  └── {"cover_drive": 0, "cut_shot": 1, "defend": 2, ...}
```

In Phase 3, your LSTM will receive:

- **Input per sample:** `(30, 132)` — 30 timesteps of 132 features
- **Output per sample:** one integer 0–7 — the predicted shot class

---

## 13. Data Quality Guidelines

These are the targets you should hit before moving to Phase 3. A model trained on less data will still work — but accuracy will suffer.

| Metric | Minimum | Good | Excellent |
|---|---|---|---|
| Sequences per class (before aug) | 30 | 50 | 100+ |
| Sequences per class (after aug) | 120 | 200 | 400+ |
| Detection rate (from audit) | 80% | 90% | 95%+ |
| Average visibility score | 0.6 | 0.75 | 0.85+ |
| Class imbalance ratio | < 5:1 | < 3:1 | < 2:1 |
| Motion score (mean) | > 0.003 | > 0.005 | > 0.008 |

**Class imbalance** is when you have 200 cover drives but only 30 defends. The model will learn to predict cover drive all the time and ignore defend. Fix it by recording more of the underrepresented shots before augmenting.

---

## 14. Troubleshooting

### "Only N valid frames — need 30. Skipping."

Your video is too short or MediaPipe could not detect the pose for enough consecutive frames.

**Fix:** Re-record with better lighting, make sure your full body is visible, and record longer clips (at least 3 seconds per shot).

### Very few sequences extracted despite many videos

Your `MIN_VISIBILITY` threshold in `extract_sequences.py` may be too strict.

**Fix:** Lower `MIN_VISIBILITY` from `0.5` to `0.3` and re-run extraction.

### Label not recognised — `ValueError: Cannot determine label from filename`

Your video filename does not match any of the `VALID_LABELS`.

**Fix:** Rename your video files so they start with a valid label. Example: `cover_drive_session1.mp4`.

### `ModuleNotFoundError: sklearn`

```bash
pip install scikit-learn
```

### Dataset highly imbalanced — one class has 10× more samples

Run the live recorder (`live_recorder.py`) specifically on the underrepresented shots. Focus sessions of 20–30 minutes on just those shots until counts balance out.

### Augmented data hurts accuracy

Your original data may be very high quality but augmentation introduced unrealistic variations.

**Fix:** Remove the `augment_time_warp` step — it is the most aggressive augmentation. Keep only `jitter` and `mirror`.

---

## 15. Phase 2 Checklist

Complete all items before moving to Phase 3.

- [ ] All Phase 1 videos audited — unusable videos re-recorded
- [ ] `extract_sequences.py` run successfully
- [ ] At least 30 sequences per shot type extracted (before augmentation)
- [ ] `inspect_data.py` run — trajectory plots look smooth and varied
- [ ] `clean_data.py` run — static and noisy sequences removed
- [ ] `augment_data.py` run — dataset expanded 4×
- [ ] `build_split.py` run — `X_train.npy`, `X_val.npy`, `X_test.npy` saved
- [ ] `dataset_summary.py` run — all classes ≥ 50 sequences shown
- [ ] `label_map.json` exists and maps all shot types to integers
- [ ] You can explain the shape `(30, 132)` and what each dimension means
- [ ] `requirements.txt` updated with `matplotlib` and `scikit-learn`

---

## 16. What Comes Next — Phase 3 Preview

In Phase 3 you will:

1. Load `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy` with NumPy
2. Build a **PyTorch LSTM** model that takes `(batch, 30, 132)` as input
3. Train it for 50–100 epochs, tracking training and validation loss
4. Plot a confusion matrix — a grid showing which shots get confused with which
5. Export the trained model as `models/shot_classifier.pt`
6. Load the model back in a **live inference script** that reads your webcam and predicts your shot in real time

The LSTM will be small — 2 layers, 64 hidden units — and will train in under 10 minutes on CPU. By the end of Phase 3 you will have a live window that shows the shot label appearing on screen within 1 second of you completing a swing.

---

*Cricket AI Project — Phase 2 Guide*  
*Built as part of a real-time cricket batting analysis system*

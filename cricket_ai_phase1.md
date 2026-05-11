# Cricket AI — Phase 1: Environment Setup & Live Pose Detection

> **Goal:** Get MediaPipe detecting your body keypoints in real time from a webcam feed.  
> **Duration:** 1–2 weeks  
> **Difficulty:** Beginner  
> **Prerequisite:** Basic Python knowledge (variables, loops, functions)

---

## Implementation notes (deviations from this guide)

The actual code in `phase1_pose/` differs from the snippets below in two
deliberate ways:

1. **MediaPipe API.** All scripts use the modern **Tasks API**
   (`mediapipe.tasks.python.vision.PoseLandmarker`) instead of the deprecated
   `mp.solutions.pose` shown in the examples. The model file
   `pose_landmarker_heavy.task` is auto-downloaded into `models/` by
   `phase1_pose/pose_landmarker_utils.py` on first run.
2. **Dataset source.** Step 6 ("Record Yourself Batting") is satisfied by
   downloading the public Hugging Face dataset
   [`rokmr/cricket-shot`](https://huggingface.co/datasets/rokmr/cricket-shot)
   (10 broadcast-style cricket-shot classes, 1,750 clips, 2.89 GB) instead of
   filming self-recordings. The original `record_batting.py` script remains in
   the repo for later fine-tuning. See section 17 below.

---

## Table of Contents

1. [What You Will Build](#1-what-you-will-build)
2. [How It Works — The Concepts](#2-how-it-works--the-concepts)
3. [System Requirements](#3-system-requirements)
4. [Project Folder Structure](#4-project-folder-structure)
5. [Step 1 — Install Python and Create a Virtual Environment](#5-step-1--install-python-and-create-a-virtual-environment)
6. [Step 2 — Install Dependencies](#6-step-2--install-dependencies)
7. [Step 3 — Test Your Webcam](#7-step-3--test-your-webcam)
8. [Step 4 — Run MediaPipe Pose Detection](#8-step-4--run-mediapipe-pose-detection)
9. [Step 5 — Extract and Print Keypoint Coordinates](#9-step-5--extract-and-print-keypoint-coordinates)
10. [Step 6 — Record Yourself Batting](#10-step-6--record-yourself-batting)
11. [Step 7 — Visualise Keypoints on a Still Frame](#11-step-7--visualise-keypoints-on-a-still-frame)
12. [Troubleshooting](#12-troubleshooting)
13. [Understanding the Keypoints](#13-understanding-the-keypoints)
14. [Cricket-Specific Keypoints to Focus On](#14-cricket-specific-keypoints-to-focus-on)
15. [Phase 1 Checklist](#15-phase-1-checklist)
16. [What Comes Next — Phase 2 Preview](#16-what-comes-next--phase-2-preview)

---

## 1. What You Will Build

By the end of Phase 1, you will have a **live camera window** that shows:

- Your webcam feed running at 30 fps
- A skeleton overlay drawn on top of your body in real time
- 33 coloured landmark dots at your joints (wrists, elbows, shoulders, hips, knees, ankles, etc.)
- Connection lines between joints forming a stick figure
- Your keypoint coordinates printed to the console in real time

This is your foundation. Everything in Phase 2–6 builds on top of this working camera + skeleton pipeline.

---

## 2. How It Works — The Concepts

### What is MediaPipe?

MediaPipe is a free, open-source framework built by Google. It includes a pre-trained pose estimation model called **MediaPipe Pose** (also called BlazePose). This model was trained on millions of human images and can detect 33 body keypoints just from a normal RGB camera image — no depth sensor needed.

You do **not** train this model yourself. You simply install it and call it.

### What is a Keypoint?

A keypoint (also called a landmark) is a specific point on the human body — for example, the left wrist, right shoulder, or nose. MediaPipe Pose detects 33 keypoints per frame:

```
Each keypoint gives you:
  x  — horizontal position (0.0 to 1.0, relative to frame width)
  y  — vertical position   (0.0 to 1.0, relative to frame height)
  z  — depth estimate      (negative = closer to camera)
  visibility — confidence that the joint is visible (0.0 to 1.0)
```

So for every frame your camera captures, you get a 33 × 4 matrix of numbers describing your body position. This is the raw data your shot classifier will later learn from.

### What is OpenCV?

OpenCV (cv2) is the standard Python library for working with images and video. You will use it to:

- Open the webcam feed
- Read frames one at a time
- Draw the skeleton overlay on each frame
- Display the result in a window

### The Pipeline

```
Webcam → OpenCV reads frame → MediaPipe processes frame → 33 keypoints returned
→ OpenCV draws skeleton on frame → Window displays result
```

---

## 3. System Requirements

| Item | Minimum | Recommended |
|---|---|---|
| OS | Windows 10 / Ubuntu 20.04 / macOS 11 | Ubuntu 22.04 or Windows 11 |
| RAM | 4 GB | 8 GB |
| Webcam | 720p built-in | 1080p external (Logitech C920) |
| Python | 3.9 | 3.10 or 3.11 |
| CPU | Any modern Intel/AMD/ARM | — |
| GPU | Not required for Phase 1 | — |
| Disk space | ~500 MB (for libraries) | — |
| Internet | Required for initial install | — |

> **Note for laptop users:** Plug in your charger while running the camera pipeline. Python video processing uses significant CPU and battery throttling will cause frame drops.

---

## 4. Project Folder Structure

Create this folder layout now. You will add to it in each phase.

```
cricket-ai/
│
├── phase1_pose/
│   ├── test_webcam.py          ← Step 3: basic camera test
│   ├── pose_live.py            ← Step 4: live skeleton detection
│   ├── pose_keypoints.py       ← Step 5: print coordinates
│   ├── record_batting.py       ← Step 6: record batting video
│   └── visualise_frame.py      ← Step 7: analyse a single frame
│
├── data/                       ← Phase 2 will fill this
├── models/                     ← Phase 3 will fill this
├── requirements.txt
└── README.md
```

Create it with these terminal commands:

```bash
mkdir cricket-ai
cd cricket-ai
mkdir phase1_pose data models
touch requirements.txt README.md
```

---

## 5. Step 1 — Install Python and Create a Virtual Environment

### Install Python

Download Python 3.10 or 3.11 from [python.org](https://www.python.org/downloads/). During installation on Windows, **check the box "Add Python to PATH"**.

Verify the installation:

```bash
python --version
# Should print: Python 3.10.x or 3.11.x
```

### Create a Virtual Environment

A virtual environment keeps your project's libraries separate from other Python projects on your system. This avoids version conflicts.

```bash
# Navigate into your project folder
cd cricket-ai

# Create the virtual environment
python -m venv venv

# Activate it
# On Windows:
venv\Scripts\activate

# On macOS / Linux:
source venv/bin/activate
```

After activation, your terminal prompt will start with `(venv)`. Always activate your virtual environment before working on this project.

To deactivate when you are done:

```bash
deactivate
```

---

## 6. Step 2 — Install Dependencies

With your virtual environment active, install the required libraries:

```bash
pip install opencv-python mediapipe numpy
```

**What each package does:**

| Package | Version | Purpose |
|---|---|---|
| `opencv-python` | 4.9.x | Read webcam, draw overlays, display frames |
| `mediapipe` | 0.10.x | Pre-trained pose detection model |
| `numpy` | 1.26.x | Numerical arrays for keypoint data |

Save them to your requirements file:

```bash
pip freeze > requirements.txt
```

Verify installations:

```bash
python -c "import cv2; print('OpenCV:', cv2.__version__)"
python -c "import mediapipe; print('MediaPipe:', mediapipe.__version__)"
python -c "import numpy; print('NumPy:', numpy.__version__)"
```

All three should print version numbers without any errors.

---

## 7. Step 3 — Test Your Webcam

Before adding any AI, confirm your webcam works with OpenCV.

Create `phase1_pose/test_webcam.py`:

```python
import cv2

# 0 = default webcam. Try 1 or 2 if you have multiple cameras.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam. Check your camera index.")
    exit()

print("Webcam opened successfully.")
print(f"Resolution: {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))} x "
      f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
print(f"FPS: {cap.get(cv2.CAP_PROP_FPS)}")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Failed to read frame.")
        break

    # Mirror the frame so it feels like a selfie camera
    frame = cv2.flip(frame, 1)

    # Show a basic label
    cv2.putText(frame, "Webcam Test — Press Q to quit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 0), 2)

    cv2.imshow("Webcam Test", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Camera released.")
```

Run it:

```bash
python phase1_pose/test_webcam.py
```

You should see a live video window. If you see yourself, you are ready for Step 4.

**Common issues:**

- `cv2.error: (-5) null pointer` → Camera is in use by another app (Zoom, Teams). Close them.
- Black screen → Try `cv2.VideoCapture(1)` instead of `0`.
- Very low FPS → Make sure no other programs are running in the background.

---

## 8. Step 4 — Run MediaPipe Pose Detection

This is the main script for Phase 1. It opens your webcam and draws the 33-landmark skeleton on every frame in real time.

Create `phase1_pose/pose_live.py`:

```python
import cv2
import mediapipe as mp
import time

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_pose     = mp.solutions.pose
mp_drawing  = mp.solutions.drawing_utils
mp_styles   = mp.solutions.drawing_styles

# Pose model configuration
pose = mp_pose.Pose(
    static_image_mode=False,      # False = video/live mode (faster)
    model_complexity=1,           # 0=Lite, 1=Full, 2=Heavy (accuracy vs speed)
    smooth_landmarks=True,        # Smooths jitter between frames
    enable_segmentation=False,    # Body mask — not needed in Phase 1
    min_detection_confidence=0.5, # How confident before declaring a detection
    min_tracking_confidence=0.5   # How confident before re-detecting
)

# ── Webcam setup ─────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# FPS tracking
prev_time = 0

print("Starting pose detection. Press Q to quit.")

# ── Main loop ─────────────────────────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror so it feels natural
    frame = cv2.flip(frame, 1)

    # MediaPipe needs RGB; OpenCV gives BGR — convert
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Run pose detection
    rgb_frame.flags.writeable = False          # Small speed optimisation
    results = pose.process(rgb_frame)
    rgb_frame.flags.writeable = True

    # ── Draw skeleton ─────────────────────────────────────────────────────────
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
        )

    # ── FPS counter ───────────────────────────────────────────────────────────
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time + 1e-9)
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # ── Detection status ──────────────────────────────────────────────────────
    status = "Pose detected" if results.pose_landmarks else "No pose detected"
    colour = (0, 255, 0)        if results.pose_landmarks else (0, 0, 255)
    cv2.putText(frame, status, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

    cv2.imshow("Cricket AI — Pose Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ── Cleanup ───────────────────────────────────────────────────────────────────
cap.release()
cv2.destroyAllWindows()
pose.close()
print("Done.")
```

Run it:

```bash
python phase1_pose/pose_live.py
```

You should see a live window with a coloured skeleton drawn over your body. The FPS counter shows how fast the pipeline is running. Aim for 20+ FPS for smooth real-time response.

### Understanding `model_complexity`

| Value | Speed | Accuracy | Use when |
|---|---|---|---|
| `0` (Lite) | Fastest | Lower | Slow laptop, FPS < 15 |
| `1` (Full) | Balanced | Good | Most cases — use this |
| `2` (Heavy) | Slowest | Best | For analysis on recorded video |

---

## 9. Step 5 — Extract and Print Keypoint Coordinates

Now print the actual numbers behind the skeleton — these are the values your model will learn from in Phase 3.

Create `phase1_pose/pose_keypoints.py`:

```python
import cv2
import mediapipe as mp
import numpy as np

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

# Named landmark indices for easy reference
KEYPOINTS_OF_INTEREST = {
    "nose":           mp_pose.PoseLandmark.NOSE,
    "left_shoulder":  mp_pose.PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": mp_pose.PoseLandmark.RIGHT_SHOULDER,
    "left_elbow":     mp_pose.PoseLandmark.LEFT_ELBOW,
    "right_elbow":    mp_pose.PoseLandmark.RIGHT_ELBOW,
    "left_wrist":     mp_pose.PoseLandmark.LEFT_WRIST,
    "right_wrist":    mp_pose.PoseLandmark.RIGHT_WRIST,
    "left_hip":       mp_pose.PoseLandmark.LEFT_HIP,
    "right_hip":      mp_pose.PoseLandmark.RIGHT_HIP,
    "left_knee":      mp_pose.PoseLandmark.LEFT_KNEE,
    "right_knee":     mp_pose.PoseLandmark.RIGHT_KNEE,
    "left_ankle":     mp_pose.PoseLandmark.LEFT_ANKLE,
    "right_ankle":    mp_pose.PoseLandmark.RIGHT_ANKLE,
}

def extract_keypoints(results):
    """
    Flatten all 33 landmarks into a 1D NumPy array of shape (132,).
    Format: [x0, y0, z0, vis0, x1, y1, z1, vis1, ..., x32, y32, z32, vis32]
    Returns zeros if no pose is detected.
    """
    if results.pose_landmarks:
        landmarks = results.pose_landmarks.landmark
        keypoints = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks]
        ).flatten()
        return keypoints
    else:
        return np.zeros(33 * 4)


pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
frame_count = 0

print("Extracting keypoints. Press Q to quit.")
print(f"{'Landmark':<20} {'X':>8} {'Y':>8} {'Z':>8} {'Vis':>8}")
print("-" * 52)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    rgb.flags.writeable = False
    results = pose.process(rgb)
    rgb.flags.writeable = True

    # Draw skeleton
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
        )

    # Extract flat keypoint array
    keypoints = extract_keypoints(results)

    # Print selected joints every 15 frames (to avoid flooding the console)
    frame_count += 1
    if frame_count % 15 == 0 and results.pose_landmarks:
        print(f"\n--- Frame {frame_count} ---")
        for name, landmark_enum in KEYPOINTS_OF_INTEREST.items():
            idx = landmark_enum.value
            x, y, z, vis = keypoints[idx*4 : idx*4 + 4]
            print(f"{name:<20} {x:>8.4f} {y:>8.4f} {z:>8.4f} {vis:>8.4f}")

    # Show keypoint array shape info on frame
    cv2.putText(frame, f"Keypoint array shape: {keypoints.shape}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(frame, f"Total values: {len(keypoints)} (33 joints x 4)",
                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    cv2.imshow("Cricket AI — Keypoints", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pose.close()
```

Run it and watch the console. You will see numbers like:

```
--- Frame 15 ---
Landmark              X        Y        Z      Vis
left_wrist       0.4821   0.6203  -0.1241   0.9983
right_wrist      0.5634   0.5901  -0.0892   0.9971
left_shoulder    0.4102   0.4311  -0.0023   0.9997
...
```

Those numbers are your shot data. When you swing for a cover drive, those numbers change in a specific pattern. That pattern is what the LSTM learns in Phase 3.

---

## 10. Step 6 — Record Yourself Batting

Record video of yourself playing different shots. You will use these recordings in Phase 2 to build your dataset and in Phase 3 to verify your model.

Create `phase1_pose/record_batting.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import os
from datetime import datetime

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles

SAVE_DIR = "data/raw_videos"
os.makedirs(SAVE_DIR, exist_ok=True)

# Video writer settings
FOURCC  = cv2.VideoWriter_fourcc(*"mp4v")
FPS_OUT = 30
SIZE    = (1280, 720)

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  SIZE[0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])

recording = False
writer    = None
rec_start = None

SHOT_LABEL = "cover_drive"   # ← Change this before each recording session
# Other options: pull_shot, straight_drive, sweep, cut_shot, flick, defend, leave

print(f"Recording label: {SHOT_LABEL}")
print("Controls:")
print("  R — Start / stop recording")
print("  Q — Quit")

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

    # HUD labels
    cv2.putText(frame, f"Shot: {SHOT_LABEL}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if recording:
        writer.write(frame)
        elapsed = datetime.now() - rec_start
        cv2.putText(frame, f"REC  {elapsed.seconds}s",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        # Blinking red dot indicator
        if (elapsed.microseconds // 500000) % 2 == 0:
            cv2.circle(frame, (SIZE[0] - 40, 30), 10, (0, 0, 255), -1)
    else:
        cv2.putText(frame, "Press R to record", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Cricket AI — Record Shots", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        if not recording:
            # Start recording
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename  = f"{SAVE_DIR}/{SHOT_LABEL}_{timestamp}.mp4"
            writer    = cv2.VideoWriter(filename, FOURCC, FPS_OUT, SIZE)
            rec_start = datetime.now()
            recording = True
            print(f"Recording started: {filename}")
        else:
            # Stop recording
            writer.release()
            recording = False
            print(f"Recording saved: {filename}")

    elif key == ord('q'):
        break

if recording and writer:
    writer.release()
cap.release()
cv2.destroyAllWindows()
pose.close()
```

### Recording Protocol

Follow this routine for each shot type. Good data quality in Phase 1 directly determines model accuracy in Phase 3.

**Setup:**
- Stand 1.5–2 metres from the camera
- Camera should be at hip height, showing your full body from head to feet
- Good lighting — face a window or use a room light in front of you, not behind
- Wear clothes that contrast with the background (avoid matching the wall colour)

**For each shot type, record 3 separate clips:**

| Clip | Content | Target frames |
|---|---|---|
| Clean swings | Swing the shot clearly with full follow-through | 60–90 frames each |
| Varied speed | Mix fast and slow versions of the same shot | 60–90 frames |
| Realistic play | Simulate actually facing a ball — step into it | 60–90 frames |

**Shot types to record:**

| Shot label | Description |
|---|---|
| `cover_drive` | Drive through the covers off front foot |
| `pull_shot` | Pull a short ball to leg side |
| `straight_drive` | Drive straight down the ground |
| `sweep` | Sweep across the line to leg |
| `cut_shot` | Cut a short wide ball to off side |
| `flick` | Flick off the pads to leg |
| `defend` | Forward defensive — block with soft hands |
| `leave` | Leave ball outside off stump |

---

## 11. Step 7 — Visualise Keypoints on a Still Frame

Save a single frame from your recorded video and analyse which keypoints are where. Useful for understanding your data before Phase 2.

Create `phase1_pose/visualise_frame.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import sys

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# ── Usage: python visualise_frame.py path/to/video.mp4 ───────────────────────
VIDEO_PATH   = sys.argv[1] if len(sys.argv) > 1 else "data/raw_videos/cover_drive.mp4"
FRAME_NUMBER = 30   # Which frame to analyse

cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)

ret, frame = cap.read()
cap.release()

if not ret:
    print(f"Could not read frame {FRAME_NUMBER} from {VIDEO_PATH}")
    exit()

frame = cv2.flip(frame, 1)
rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

with mp_pose.Pose(static_image_mode=True, model_complexity=2) as pose:
    results = pose.process(rgb)

if not results.pose_landmarks:
    print("No pose detected in this frame.")
    exit()

annotated = frame.copy()

# Draw all landmarks with index numbers
h, w = frame.shape[:2]
for idx, lm in enumerate(results.pose_landmarks.landmark):
    cx = int(lm.x * w)
    cy = int(lm.y * h)
    cv2.circle(annotated, (cx, cy), 5, (0, 255, 255), -1)
    cv2.putText(annotated, str(idx), (cx + 6, cy - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

# Draw connections
mp_drawing.draw_landmarks(
    annotated,
    results.pose_landmarks,
    mp_pose.POSE_CONNECTIONS
)

cv2.imshow(f"Frame {FRAME_NUMBER} — keypoints", annotated)
cv2.imwrite(f"frame_{FRAME_NUMBER}_annotated.png", annotated)
print(f"Saved: frame_{FRAME_NUMBER}_annotated.png")
cv2.waitKey(0)
cv2.destroyAllWindows()
```

Run it on one of your recorded videos:

```bash
python phase1_pose/visualise_frame.py data/raw_videos/cover_drive_20241001_143200.mp4
```

---

## 12. Troubleshooting

### MediaPipe not detecting pose

**Symptoms:** Green "Pose detected" label never appears, no skeleton drawn.

**Fix checklist:**
1. Make sure your full body is in frame — especially your feet. MediaPipe needs to see the whole body.
2. Improve lighting. Dark rooms cause detection failure.
3. Move the camera further back so more of your body is visible.
4. Lower `min_detection_confidence` to `0.3` in the `Pose()` constructor.

### Low FPS (under 15)

**Symptoms:** Video feels choppy, skeleton lags behind movement.

**Fix checklist:**
1. Change `model_complexity=1` to `model_complexity=0` (Lite mode).
2. Lower camera resolution: `cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)`.
3. Close other browser tabs and applications.
4. Make sure your Python virtual environment is active (not using system Python).

### `ImportError: No module named 'mediapipe'`

You are running Python outside your virtual environment.

```bash
# Activate venv first
source venv/bin/activate     # macOS/Linux
venv\Scripts\activate        # Windows

# Then run
python phase1_pose/pose_live.py
```

### Camera index error on Windows

```python
# Try these alternatives if index 0 doesn't work
cap = cv2.VideoCapture(1)   # Second camera
cap = cv2.VideoCapture(2)   # Third camera

# Or use DirectShow backend
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
```

### Skeleton is mirrored / facing wrong way

This is expected when you use `cv2.flip(frame, 1)`. The skeleton mirrors with the frame, which is correct — it should feel like a mirror, not a window. Leave `flip` on.

---

## 13. Understanding the Keypoints

MediaPipe Pose returns 33 landmarks. Here is the full reference:

```
ID   Name                    ID   Name
 0   nose                    17   left_pinky
 1   left_eye_inner          18   right_pinky
 2   left_eye                19   left_index
 3   left_eye_outer          20   right_index
 4   right_eye_inner         21   left_thumb
 5   right_eye               22   right_thumb
 6   right_eye_outer         23   left_hip
 7   left_ear                24   right_hip
 8   right_ear               25   left_knee
 9   mouth_left              26   right_knee
10   mouth_right             27   left_ankle
11   left_shoulder           28   right_ankle
12   right_shoulder          29   left_heel
13   left_elbow              30   right_heel
14   right_elbow             31   left_foot_index
15   left_wrist              32   right_foot_index
16   right_wrist
```

The full keypoint array is shape `(33, 4)` → flattened to `(132,)`:

```python
keypoints = np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks])
# Shape: (33, 4)

keypoints_flat = keypoints.flatten()
# Shape: (132,)  ← this is what you feed into the classifier in Phase 3
```

---

## 14. Cricket-Specific Keypoints to Focus On

For cricket shot classification, these joints carry the most information:

| Joint | Landmark IDs | Why it matters |
|---|---|---|
| Wrists | 15, 16 | Bat position and swing path |
| Elbows | 13, 14 | Arm extension, shot shape |
| Shoulders | 11, 12 | Rotation, stance |
| Hips | 23, 24 | Weight transfer, front/back foot play |
| Knees | 25, 26 | Footwork — front foot vs back foot |
| Ankles | 27, 28 | Stance width, foot movement |
| Nose | 0 | Head position — where you are watching the ball |

You can experiment in Phase 2 with using only these 13 joints instead of all 33 — it reduces input size from 132 to 52 values and may actually improve accuracy by removing irrelevant features (fingers, face microlandmarks).

---

## 15. Phase 1 Checklist

Complete all items before moving to Phase 2.

- [x] Python 3.10+ installed and verified (using 3.12 — works fine with the Tasks API).
- [x] Virtual environment created and activated (`venv/`).
- [x] `opencv-python`, `mediapipe`, `numpy` installed; plus `datasets` and `huggingface_hub` for dataset download.
- [x] `requirements.txt` saved (pinned via `pip freeze`).
- [x] Webcam test passes — `phase1_pose/test_webcam.py` shows live video.
- [x] Skeleton overlay working in real time — `phase1_pose/pose_live.py` (Tasks API).
- [x] Console prints keypoint coordinates correctly — `phase1_pose/pose_keypoints.py`.
- [x] Dataset clips populated into `data/raw_videos/<split>/<class>/<NNNN>.avi` — 1,750 clips across 10 classes from `rokmr/cricket-shot` (substituted for self-recording; see section 17).
- [x] Per-split / per-class summary written to `data/dataset_summary.csv` and pose detection sanity-checked via `phase1_pose/check_dataset_pose.py`.
- [x] Can explain what each keypoint coordinate (x, y, z, visibility) means — see section 13.

### Known caveat

The `check_dataset_pose.py` sanity run shows ~62% pose-detection on the broadcast clips, with several classes (`cover`, `defense`, `hook`, `late_cut`, `lofted`, `straight`) below 80%. This is expected — broadcast TV framing places the batsman small/far in the frame. Phase 2 will need cropping or zooming around the batter for those classes.

---

## 17. Dataset path — HF `rokmr/cricket-shot`

Instead of recording yourself, the project pulls a pre-labelled public
dataset of 1,750 broadcast cricket clips from Hugging Face. This skips the
recording step entirely but locks in a side-on / TV-broadcast camera angle,
so any final webcam UX must require the player to stand side-on to the
camera (mimicking the broadcast viewpoint).

### Classes (10)

| ID | Class       | ID | Class       |
|----|-------------|----|-------------|
| 0  | `cover`     | 5  | `lofted`    |
| 1  | `defense`   | 6  | `pull`      |
| 2  | `flick`     | 7  | `square_cut`|
| 3  | `hook`      | 8  | `straight`  |
| 4  | `late_cut`  | 9  | `sweep`     |

### Download

`phase1_pose/download_cricketshot.py` does the following:

1. Uses `huggingface_hub.hf_hub_download` to pull
   `cricketshot.tar.gz` (~2.89 GB) from `rokmr/cricket-shot` (falls back to
   the mirror `aroramoksh11/cricket-shot` on failure).
2. Extracts the tarball into `data/_extracted/`.
3. Copies clips into `data/raw_videos/<split>/<class>/<NNNN>.mp4` where
   `<split>` is `train`, `val`, or `test`.
4. Writes `data/dataset_summary.csv` with per-class clip counts, mean
   duration, and mean FPS.

```bash
python phase1_pose/download_cricketshot.py
```

### Sanity-check pose detection on the dataset

`phase1_pose/check_dataset_pose.py` samples a handful of clips per class,
runs the MediaPipe Tasks pose landmarker on the middle frame, and reports
the per-class detection success rate. Anything below ~80% means the camera
framing is too small/distant for MediaPipe and Phase 2 will need to crop or
zoom that class.

```bash
python phase1_pose/check_dataset_pose.py --samples 10
```

### Visualise a single frame

`phase1_pose/visualise_frame.py` (Step 7 of this guide) accepts any path
under `data/raw_videos/<split>/<class>/`:

```bash
python phase1_pose/visualise_frame.py data/raw_videos/train/cover/0000.mp4
```

---

## 16. What Comes Next — Phase 2 Preview

In Phase 2 you will write a script that:

1. Reads every video from `data/raw_videos/`
2. Runs MediaPipe on every frame
3. Extracts the 132-value keypoint array from each frame
4. Groups frames into sequences of 30 frames (one "clip" = one shot)
5. Saves each sequence with its label as a `.npy` file
6. Outputs a `dataset_summary.csv` showing how many samples you have per shot type

At the end of Phase 2 you will have a structured, labelled dataset ready to feed into an LSTM model in Phase 3.

---

*Cricket AI Project — Phase 1 Guide*  
*Built as part of a real-time cricket batting analysis system*

import os
import cv2
import time
from datetime import datetime

from pose_landmarker_utils import build_pose_landmarker, create_image
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles
from mediapipe.tasks.python.vision import drawing_utils

SAVE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "raw_videos"))
os.makedirs(SAVE_DIR, exist_ok=True)
FOURCC = cv2.VideoWriter_fourcc(*"mp4v")
FPS_OUT = 30
SIZE = (1280, 720)
SHOT_LABEL = "cover"  # Change this before each recording session.
# Canonical class names match the rokmr/cricket-shot dataset (10 classes):
# cover, defense, flick, hook, late_cut, lofted, pull, square_cut, straight, sweep

pose = build_pose_landmarker()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])

recording = False
writer = None
rec_start = None

print(f"Recording label: {SHOT_LABEL}")
print("Controls:")
print("  R — Start / stop recording")
print("  Q — Quit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = create_image(rgb)

    timestamp_ms = int(time.time() * 1000)
    results = pose.detect_for_video(image, timestamp_ms)

    if results.pose_landmarks:
        drawing_utils.draw_landmarks(
            frame,
            results.pose_landmarks[0],
            vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
            connection_drawing_spec=drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
        )

    cv2.putText(frame, f"Shot: {SHOT_LABEL}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    if recording:
        writer.write(frame)
        elapsed = datetime.now() - rec_start
        cv2.putText(frame, f"REC  {elapsed.seconds}s",
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        if (elapsed.microseconds // 500000) % 2 == 0:
            cv2.circle(frame, (SIZE[0] - 40, 30), 10, (0, 0, 255), -1)
    else:
        cv2.putText(frame, "Press R to record", (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Cricket AI — Record Shots", frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('r'):
        if not recording:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(SAVE_DIR, f"{SHOT_LABEL}_{timestamp}.mp4")
            writer = cv2.VideoWriter(filename, FOURCC, FPS_OUT, SIZE)
            rec_start = datetime.now()
            recording = True
            print(f"Recording started: {filename}")
        else:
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

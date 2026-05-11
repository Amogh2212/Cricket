import cv2
import time
import numpy as np

from pose_landmarker_utils import build_pose_landmarker, create_image
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles
from mediapipe.tasks.python.vision import drawing_utils

KEYPOINTS_OF_INTEREST = {
    "nose": vision.PoseLandmark.NOSE,
    "left_shoulder": vision.PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": vision.PoseLandmark.RIGHT_SHOULDER,
    "left_elbow": vision.PoseLandmark.LEFT_ELBOW,
    "right_elbow": vision.PoseLandmark.RIGHT_ELBOW,
    "left_wrist": vision.PoseLandmark.LEFT_WRIST,
    "right_wrist": vision.PoseLandmark.RIGHT_WRIST,
    "left_hip": vision.PoseLandmark.LEFT_HIP,
    "right_hip": vision.PoseLandmark.RIGHT_HIP,
    "left_knee": vision.PoseLandmark.LEFT_KNEE,
    "right_knee": vision.PoseLandmark.RIGHT_KNEE,
    "left_ankle": vision.PoseLandmark.LEFT_ANKLE,
    "right_ankle": vision.PoseLandmark.RIGHT_ANKLE,
}


def extract_keypoints(results):
    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]
        return np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks]).flatten()
    return np.zeros(33 * 4)


pose = build_pose_landmarker()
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

    keypoints = extract_keypoints(results)
    frame_count += 1

    if frame_count % 15 == 0 and results.pose_landmarks:
        print(f"\n--- Frame {frame_count} ---")
        for name, landmark_enum in KEYPOINTS_OF_INTEREST.items():
            idx = landmark_enum.value
            x, y, z, vis = keypoints[idx * 4: idx * 4 + 4]
            print(f"{name:<20} {x:>8.4f} {y:>8.4f} {z:>8.4f} {vis:>8.4f}")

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

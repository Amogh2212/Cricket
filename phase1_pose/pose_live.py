import cv2
import time

from pose_landmarker_utils import build_pose_landmarker, create_image
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles
from mediapipe.tasks.python.vision import drawing_utils

pose = build_pose_landmarker()
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

prev_time = 0
print("Starting pose detection. Press Q to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = create_image(rgb_frame)

    timestamp_ms = int(time.time() * 1000)
    results = pose.detect_for_video(image, timestamp_ms)

    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]
        drawing_utils.draw_landmarks(
            frame,
            landmarks,
            vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
            connection_drawing_spec=drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
        )

    curr_time = time.time()
    fps = 1 / (curr_time - prev_time + 1e-9)
    prev_time = curr_time
    cv2.putText(frame, f"FPS: {int(fps)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    status = "Pose detected" if results.pose_landmarks else "No pose detected"
    colour = (0, 255, 0) if results.pose_landmarks else (0, 0, 255)
    cv2.putText(frame, status, (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)

    cv2.imshow("Cricket AI — Pose Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
pose.close()
print("Done.")

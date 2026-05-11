import argparse
import os
import cv2

from pose_landmarker_utils import build_pose_landmarker, create_image
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

DEFAULT_VIDEO = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "data", "raw_videos", "cover_drive.mp4")
)

parser = argparse.ArgumentParser(description="Annotate a single frame with MediaPipe pose landmarks.")
parser.add_argument("video", nargs="?", default=DEFAULT_VIDEO, help="Path to input video")
parser.add_argument("--frame", type=int, default=30, help="Frame number to annotate (default 30)")
parser.add_argument("--no-show", action="store_true", help="Skip the cv2.imshow window (headless / scripted runs)")
parser.add_argument("--mirror", action="store_true",
                    help="Horizontally flip the frame before detection (useful for selfie-cam clips, "
                         "wrong for broadcast clips)")
args = parser.parse_args()

VIDEO_PATH = args.video
FRAME_NUMBER = args.frame

pose = build_pose_landmarker(mode="image")
cap = cv2.VideoCapture(VIDEO_PATH)
cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_NUMBER)
ret, frame = cap.read()
cap.release()

if not ret:
    print(f"Could not read frame {FRAME_NUMBER} from {VIDEO_PATH}")
    exit()

if args.mirror:
    frame = cv2.flip(frame, 1)
rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
image = create_image(rgb)
results = pose.detect(image)

if not results.pose_landmarks:
    print("No pose detected in this frame.")
    exit()

annotated = frame.copy()
pose_landmarks = results.pose_landmarks[0]

drawing_utils.draw_landmarks(
    annotated,
    pose_landmarks,
    vision.PoseLandmarksConnections.POSE_LANDMARKS,
    landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
    connection_drawing_spec=drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
)

h, w = annotated.shape[:2]
for idx, lm in enumerate(pose_landmarks):
    cx = int(lm.x * w)
    cy = int(lm.y * h)
    cv2.circle(annotated, (cx, cy), 5, (0, 255, 255), -1)
    cv2.putText(annotated, str(idx), (cx + 6, cy - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

output_path = f"frame_{FRAME_NUMBER}_annotated.png"
cv2.imwrite(output_path, annotated)
print(f"Saved: {output_path}")
if not args.no_show:
    cv2.imshow(f"Frame {FRAME_NUMBER} — keypoints", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
pose.close()

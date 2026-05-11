"""Real-time cricket shot inference from webcam keypoint sequences."""
import collections
import json
import time

import cv2
import numpy as np
import torch
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_styles, drawing_utils

from phase1_pose.pose_landmarker_utils import build_pose_landmarker, create_image
from phase3_model.dataset import preprocess_sequences
from phase3_model.model import CricketShotLSTM

MODEL_PATH = "models/shot_classifier.pt"
CONFIG_PATH = "models/shot_classifier_config.json"
LABEL_MAP_PATH = "data/label_map.json"
NORM_MEAN_PATH = "models/norm_mean.npy"
NORM_STD_PATH = "models/norm_std.npy"

SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_WINDOW = 5


def load_resources():
    device = torch.device("cpu")
    model = CricketShotLSTM.from_config(CONFIG_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    with open(CONFIG_PATH) as f:
        config = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}

    norm_mean = np.load(NORM_MEAN_PATH)
    norm_std = np.load(NORM_STD_PATH)
    return model, idx_to_label, norm_mean, norm_std, config, device


def extract_keypoints(results) -> np.ndarray | None:
    if not results.pose_landmarks or not results.pose_landmarks[0]:
        return None
    landmarks = results.pose_landmarks[0]
    if len(landmarks) != 33:
        return None
    return np.array([[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks], dtype=np.float32).flatten()


@torch.no_grad()
def predict(model, sequence, mean, std, config, idx_to_label, device):
    features = preprocess_sequences(
        sequence[None, ...],
        pose_normalise=config.get("pose_normalise", False),
        add_velocity=config.get("add_velocity", False),
    )[0]
    seq_norm = (features - mean.squeeze()) / std.squeeze()
    tensor = torch.from_numpy(seq_norm.astype(np.float32)).unsqueeze(0).to(device)
    probs = model.predict_proba(tensor).squeeze(0).cpu().numpy()
    top_idx = int(probs.argmax())
    return idx_to_label[top_idx], float(probs[top_idx]), probs


def smooth_prediction(recent_predictions):
    confident = [item for item in recent_predictions if item[1] >= CONFIDENCE_THRESHOLD]
    if not confident:
        return "...", 0.0
    counts = collections.Counter(label for label, _ in confident)
    label, _ = counts.most_common(1)[0]
    confidences = [conf for pred_label, conf in confident if pred_label == label]
    return label, float(np.mean(confidences))


def draw_overlay(frame, label, confidence, fps, buffer_len):
    h, w = frame.shape[:2]
    banner = frame.copy()
    cv2.rectangle(banner, (0, 0), (w, 95), (0, 0, 0), -1)
    cv2.addWeighted(banner, 0.55, frame, 0.45, 0, frame)

    if label != "..." and confidence >= CONFIDENCE_THRESHOLD:
        text = label.replace("_", " ").upper()
        colour = (50, 220, 80)
        subtext = f"{confidence * 100:.1f}% confidence"
    else:
        text = "..."
        colour = (170, 170, 170)
        subtext = "collecting motion" if buffer_len < SEQUENCE_LENGTH else f"low confidence ({confidence * 100:.1f}%)"

    cv2.putText(frame, text, (16, 52), cv2.FONT_HERSHEY_DUPLEX, 1.25, colour, 2)
    cv2.putText(frame, subtext, (18, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)
    cv2.putText(frame, f"FPS {fps:.1f} | Buffer {buffer_len}/{SEQUENCE_LENGTH}", (w - 260, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 220, 220), 1)


def main():
    model, idx_to_label, norm_mean, norm_std, config, device = load_resources()
    pose = build_pose_landmarker(mode="video")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    keypoint_buffer = collections.deque(maxlen=SEQUENCE_LENGTH)
    recent_predictions = collections.deque(maxlen=SMOOTHING_WINDOW)
    display_label = "..."
    display_confidence = 0.0
    prev_time = time.time()

    print("Starting live inference. Press Q to quit.")
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int(time.time() * 1000)
            results = pose.detect_for_video(create_image(rgb), timestamp_ms)

            if results.pose_landmarks:
                drawing_utils.draw_landmarks(
                    frame,
                    results.pose_landmarks[0],
                    vision.PoseLandmarksConnections.POSE_LANDMARKS,
                    landmark_drawing_spec=drawing_styles.get_default_pose_landmarks_style(),
                    connection_drawing_spec=drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2),
                )
                keypoints = extract_keypoints(results)
                if keypoints is not None:
                    keypoint_buffer.append(keypoints)

            if len(keypoint_buffer) == SEQUENCE_LENGTH:
                sequence = np.array(keypoint_buffer, dtype=np.float32)
                label, confidence, _ = predict(model, sequence, norm_mean, norm_std, config, idx_to_label, device)
                recent_predictions.append((label, confidence))
                display_label, display_confidence = smooth_prediction(recent_predictions)

            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now
            draw_overlay(frame, display_label, display_confidence, fps, len(keypoint_buffer))

            cv2.imshow("Cricket AI - Live Shot Classifier", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose.close()


if __name__ == "__main__":
    main()

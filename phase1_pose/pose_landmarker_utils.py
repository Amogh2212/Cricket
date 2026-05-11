import os
import urllib.request

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core import image as mp_image
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

MODEL_VARIANT = os.getenv("POSE_MODEL_VARIANT", "heavy").strip().lower()
MODEL_FILENAMES = {
    "lite": "pose_landmarker_lite.task",
    "full": "pose_landmarker_full.task",
    "heavy": "pose_landmarker_heavy.task",
}
MODEL_URLS = {
    variant: (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        f"pose_landmarker_{variant}/float16/1/pose_landmarker_{variant}.task"
    )
    for variant in MODEL_FILENAMES
}


def get_model_variant() -> str:
    if MODEL_VARIANT not in MODEL_FILENAMES:
        valid = ", ".join(sorted(MODEL_FILENAMES))
        raise ValueError(f"Unsupported POSE_MODEL_VARIANT={MODEL_VARIANT!r}. Use one of: {valid}")
    return MODEL_VARIANT


def get_model_path() -> str:
    variant = get_model_variant()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_dir = os.path.join(root, "models")
    os.makedirs(models_dir, exist_ok=True)
    return os.path.join(models_dir, MODEL_FILENAMES[variant])


def download_model(model_path: str) -> None:
    variant = get_model_variant()
    print(f"Downloading MediaPipe pose landmarker model to: {model_path}")
    urllib.request.urlretrieve(MODEL_URLS[variant], model_path)
    print("Download complete.")


def ensure_model() -> str:
    model_path = get_model_path()
    if not os.path.exists(model_path):
        download_model(model_path)
    return model_path


def build_pose_landmarker(mode: str = "video") -> vision.PoseLandmarker:
    """Build a PoseLandmarker.

    Pass ``mode='video'`` for a stream of frames (use ``detect_for_video``),
    or ``mode='image'`` for one-off still frames (use ``detect``).
    """
    model_path = ensure_model()
    base_options = python.BaseOptions(model_asset_path=model_path)
    running_mode = {
        "video": VisionTaskRunningMode.VIDEO,
        "image": VisionTaskRunningMode.IMAGE,
    }[mode]
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    return vision.PoseLandmarker.create_from_options(options)


def create_image(rgb_frame):
    return mp_image.Image(mp_image.ImageFormat.SRGB, rgb_frame)

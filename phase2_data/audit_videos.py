"""Phase 2 — Step 1: Audit every video for pose-detection quality.

Walks ``data/raw_videos/<split>/<class>/*.avi``, runs a **video-mode**
PoseLandmarker (Tasks API) over every frame, and writes per-video metrics
to ``data/video_audit.json``.

    python phase2_data/audit_videos.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

# ── project imports ──────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phase1_pose.pose_landmarker_utils import build_pose_landmarker, create_image

# ── paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
RAW_VIDEO_DIR = PROJECT_ROOT / "data" / "raw_videos"
AUDIT_REPORT  = PROJECT_ROOT / "data" / "video_audit.json"

SPLITS  = ["train", "val", "test"]
CLASSES = ["cover", "defense", "flick", "hook", "late_cut",
           "lofted", "pull", "square_cut", "straight", "sweep"]

# Detection verdict thresholds
MIN_DETECTION_RATE = 0.80
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv"}


def audit_video(video_path: Path) -> dict:
    """Run the Tasks-API PoseLandmarker over every frame and return metrics."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"error": f"Cannot open {video_path}"}

    total_frames    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps             = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration_sec    = total_frames / fps
    detected_frames = 0
    visibility_sum  = 0.0
    visibility_count = 0

    # Build a fresh video-mode landmarker for this clip
    pose = build_pose_landmarker(mode="video")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = create_image(rgb)
        timestamp_ms = int(frame_idx / fps * 1000)

        results = pose.detect_for_video(mp_img, timestamp_ms)

        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            detected_frames += 1
            for lm in results.pose_landmarks[0]:
                visibility_sum   += lm.visibility
                visibility_count += 1

        frame_idx += 1

    cap.release()
    pose.close()

    detection_rate   = detected_frames / max(total_frames, 1)
    avg_visibility   = visibility_sum / max(visibility_count, 1)
    usable_sequences = detected_frames // 30

    if detection_rate >= MIN_DETECTION_RATE and usable_sequences >= 3:
        verdict = "good"
    elif detection_rate >= 0.5 and usable_sequences >= 1:
        verdict = "poor"
    else:
        verdict = "unusable"

    return {
        "file":              str(video_path.relative_to(RAW_VIDEO_DIR)),
        "split":             video_path.parent.parent.name if video_path.parent.parent != RAW_VIDEO_DIR else video_path.parent.name,
        "class":             video_path.parent.name,
        "total_frames":      total_frames,
        "detected_frames":   detected_frames,
        "detection_rate":    round(detection_rate, 3),
        "avg_visibility":    round(avg_visibility, 3),
        "fps":               round(fps, 1),
        "duration_sec":      round(duration_sec, 2),
        "usable_sequences":  usable_sequences,
        "verdict":           verdict,
    }


def main() -> int:
    all_results: list[dict] = []

    # Print header
    print(f"{'Split':<6} {'Class':<12} {'File':<20} {'Frames':>7} "
          f"{'Detect%':>8} {'Visibility':>10} {'Seqs':>5} {'Verdict':>10}")
    print("-" * 85)

    # Per-(split, class) aggregates for summary
    agg: dict[tuple[str, str], dict] = {}

    for split in SPLITS:
        for cls in CLASSES:
            cls_dir = RAW_VIDEO_DIR / split / cls
            if not cls_dir.is_dir():
                continue
            videos = sorted(p for p in cls_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in VIDEO_EXTS)
            for vf in videos:
                metrics = audit_video(vf)
                all_results.append(metrics)

                if "error" in metrics:
                    print(f"  ERROR: {metrics['error']}")
                    continue

                print(
                    f"{split:<6} {cls:<12} {vf.name:<20} "
                    f"{metrics['total_frames']:>7} "
                    f"{metrics['detection_rate']*100:>7.1f}% "
                    f"{metrics['avg_visibility']:>10.3f} "
                    f"{metrics['usable_sequences']:>5} "
                    f"  {metrics['verdict']}"
                )

                key = (split, cls)
                if key not in agg:
                    agg[key] = {"n": 0, "det_sum": 0.0, "vis_sum": 0.0,
                                "good": 0, "poor": 0, "unusable": 0}
                agg[key]["n"] += 1
                agg[key]["det_sum"] += metrics["detection_rate"]
                agg[key]["vis_sum"] += metrics["avg_visibility"]
                agg[key][metrics["verdict"]] += 1

    # ── Summary table ────────────────────────────────────────────────────────
    print(f"\n{'='*85}")
    print(f"{'Split':<6} {'Class':<12} {'Videos':>7} {'Avg Det%':>9} "
          f"{'Avg Vis':>8} {'Good':>5} {'Poor':>5} {'Bad':>5}")
    print("-" * 60)
    for (split, cls), a in sorted(agg.items()):
        n = a["n"]
        print(f"{split:<6} {cls:<12} {n:>7} "
              f"{a['det_sum']/n*100:>8.1f}% "
              f"{a['vis_sum']/n:>8.3f} "
              f"{a['good']:>5} {a['poor']:>5} {a['unusable']:>5}")

    # ── Save JSON report ─────────────────────────────────────────────────────
    AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(AUDIT_REPORT, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAudit report saved: {AUDIT_REPORT}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

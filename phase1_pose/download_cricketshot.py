"""Download and extract the rokmr/cricket-shot dataset from Hugging Face.

The repo ships a single 2.89 GB ``cricketshot.tar.gz`` tarball plus a small
``class_mapping.json``. We pull the tarball with ``huggingface_hub``,
extract it under ``data/raw_videos/<split>/<class>/<idx>.mp4``, and emit a
``data/dataset_summary.csv`` describing the result.

Run from the project root:

    python phase1_pose/download_cricketshot.py
"""
from __future__ import annotations

import csv
import os
import shutil
import sys
import tarfile
from pathlib import Path

# The hf_xet protocol can hang silently on some Windows configs (no progress,
# no error). Disable it before importing huggingface_hub so the standard HTTPS
# path is used. Override by exporting HF_HUB_DISABLE_XET=0 in your shell.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import cv2  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402

REPO_ID = "rokmr/cricket-shot"
FALLBACK_REPO_ID = "aroramoksh11/cricket-shot"
TARBALL_FILENAME = "cricketshot.tar.gz"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
HF_CACHE_DIR = DATA_DIR / "_hf_cache"
EXTRACT_DIR = DATA_DIR / "_extracted"
RAW_VIDEOS_DIR = DATA_DIR / "raw_videos"
SUMMARY_CSV = DATA_DIR / "dataset_summary.csv"

EXPECTED_CLASSES = {
    "cover", "defense", "flick", "hook", "late_cut",
    "lofted", "pull", "square_cut", "straight", "sweep",
}
EXPECTED_SPLITS = {"train", "val", "test", "validation"}


def fetch_tarball() -> Path:
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {TARBALL_FILENAME} from {REPO_ID} (~2.89 GB) ...")
    try:
        path = hf_hub_download(
            repo_id=REPO_ID,
            filename=TARBALL_FILENAME,
            repo_type="dataset",
            local_dir=str(HF_CACHE_DIR),
        )
    except Exception as primary_err:
        print(f"  primary repo failed: {primary_err}")
        print(f"  retrying via {FALLBACK_REPO_ID} ...")
        path = hf_hub_download(
            repo_id=FALLBACK_REPO_ID,
            filename=TARBALL_FILENAME,
            repo_type="dataset",
            local_dir=str(HF_CACHE_DIR),
        )
    print(f"Tarball ready: {path}")
    return Path(path)


VIDEO_EXTS = (".avi", ".mp4", ".mov", ".mkv")


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTS


def extract_tarball(tar_path: Path) -> Path:
    if EXTRACT_DIR.exists() and any(p for p in EXTRACT_DIR.rglob("*") if is_video(p)):
        print(f"Skipping extract (already has video files): {EXTRACT_DIR}")
        return EXTRACT_DIR
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Extracting {tar_path.name} -> {EXTRACT_DIR} ...")
    n_extracted = 0
    n_skipped = 0
    with tarfile.open(tar_path, mode="r:gz") as tf:
        for member in tf:
            base = os.path.basename(member.name)
            # Skip macOS resource-fork cruft: ._foo, .DS_Store
            if base.startswith("._") or base == ".DS_Store":
                n_skipped += 1
                continue
            # filter='data' avoids tar's risky path traversal options on py 3.12+
            tf.extract(member, EXTRACT_DIR, filter="data")
            n_extracted += 1
            if n_extracted % 200 == 0:
                print(f"  extracted {n_extracted} entries ...", flush=True)
    print(f"Extract complete: {n_extracted} entries (skipped {n_skipped} mac-cruft)")
    return EXTRACT_DIR


def normalise_split(name: str) -> str:
    if name == "validation":
        return "val"
    return name


def organise_into_raw_videos(extract_root: Path) -> dict[tuple[str, str], list[Path]]:
    """Walk extracted tree, copy clips into data/raw_videos/<split>/<class>/<idx>.mp4.

    Returns a mapping of (split, class_name) -> list of destination paths.
    """
    organised: dict[tuple[str, str], list[Path]] = {}

    candidate_roots = [p for p in extract_root.rglob("*") if p.is_dir() and p.name in EXPECTED_SPLITS]
    if not candidate_roots:
        raise RuntimeError(
            f"Could not find any of the split folders {EXPECTED_SPLITS} under {extract_root}. "
            "Inspect the tarball layout manually."
        )

    for split_dir in candidate_roots:
        split_name = normalise_split(split_dir.name)
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            class_name = class_dir.name
            if class_name not in EXPECTED_CLASSES:
                continue
            dest_dir = RAW_VIDEOS_DIR / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            paths: list[Path] = []
            srcs = sorted(p for p in class_dir.iterdir() if p.is_file() and is_video(p))
            for idx, src in enumerate(srcs):
                dest = dest_dir / f"{idx:04d}{src.suffix.lower()}"
                if not dest.exists():
                    shutil.copy2(src, dest)
                paths.append(dest)
            organised[(split_name, class_name)] = paths
            print(f"  {split_name}/{class_name}: {len(paths)} clips")
    return organised


def video_stats(path: Path) -> tuple[float, float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return 0.0, 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    duration = frames / fps if fps > 0 else 0.0
    return duration, fps


def write_summary(organised: dict[tuple[str, str], list[Path]]) -> None:
    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for (split, cls), paths in sorted(organised.items()):
        if not paths:
            rows.append((split, cls, 0, 0.0, 0.0))
            continue
        durations = []
        fpss = []
        for p in paths:
            d, f = video_stats(p)
            durations.append(d)
            fpss.append(f)
        mean_d = sum(durations) / len(durations)
        mean_f = sum(fpss) / len(fpss)
        rows.append((split, cls, len(paths), round(mean_d, 3), round(mean_f, 2)))

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "class_name", "n_clips", "mean_duration_s", "mean_fps"])
        w.writerows(rows)
    print(f"\nWrote summary -> {SUMMARY_CSV}")
    for r in rows:
        print(f"  {r[0]:<5} {r[1]:<11} n={r[2]:>4} dur={r[3]:>5.2f}s fps={r[4]:>5.2f}")


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RAW_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)

    tar_path = fetch_tarball()
    extract_root = extract_tarball(tar_path)
    organised = organise_into_raw_videos(extract_root)
    write_summary(organised)

    total = sum(len(v) for v in organised.values())
    print(f"\nDone. Organised {total} clips into {RAW_VIDEOS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

---
name: phase2 dataset extract clean
overview: "Adapt the Phase 2 guide to our pre-split CricShot10 dataset: extract 30-frame keypoint sequences with the Tasks-API pose landmarker, audit and clean them, build train/val/test arrays without re-shuffling the existing folder split, and produce a summary report. Defer augmentation and cropping until Phase 3 metrics call for them."
todos:
  - id: scaffold
    content: Create phase2_data/ package, data/sequences, data/splits, data/plots; install matplotlib and re-pin requirements.txt
    status: done
  - id: audit
    content: Write phase2_data/audit_videos.py (Tasks API, nested layout, write data/video_audit.json)
    status: done
  - id: extract
    content: "Write phase2_data/extract_sequences.py: video-mode landmarker, 30/10 sliding window, MIN_VISIBILITY=0.4, write npy + labels.csv + label_map.json"
    status: done
  - id: inspect
    content: "Write phase2_data/inspect_data.py: motion stats + class distribution plot + per-class trajectory plots"
    status: done
  - id: clean
    content: "Write phase2_data/clean_data.py: filter broken/static/noisy sequences across all splits, back up rejects, rewrite labels.csv"
    status: done
  - id: build_split
    content: "Write phase2_data/build_split.py: stack existing-folder splits into X_/y_ npy arrays without reshuffling"
    status: done
  - id: summary
    content: "Write phase2_data/dataset_summary.py: extend data/dataset_summary.csv with sequence-level stats and reprint balance report"
    status: done
  - id: run_pipeline
    content: Run audit → extract → inspect → clean → build_split → summary, then verify all checklist items
    status: done
isProject: false
---


# Phase 2 plan — extract, clean, split

## Inputs (already on disk)

- `data/raw_videos/<split>/<class>/<NNNN>.avi` — 1,750 clips, 10 classes, pre-split 1250/250/250.
- `data/dataset_summary.csv` — Phase 1 per-class clip counts.
- [phase1_pose/pose_landmarker_utils.py](phase1_pose/pose_landmarker_utils.py) — provides `build_pose_landmarker(mode="video"|"image")` and `create_image()`.

## Outputs we will produce

- `data/sequences/<split>/<class>/<clip_NNNN>_<seq_idx>.npy` — each `(30, 132)`.
- `data/labels.csv` — columns: `filename, label, split` (rows ≈ all kept sequences).
- `data/label_map.json` — `{"cover": 0, "defense": 1, ..., "sweep": 9}` (alphabetical).
- `data/splits/X_train.npy, y_train.npy, X_val.npy, y_val.npy, X_test.npy, y_test.npy`.
- `data/video_audit.json` — per-video pose-detection metrics.
- `data/dataset_summary.csv` — overwritten with Phase 2 metrics (sequences/class, splits, etc.).
- `data/plots/class_distribution.png` and `data/plots/trajectory_<class>.png` (one per class).

## Data flow

```mermaid
flowchart LR
  rawVideos["data/raw_videos/&lt;split&gt;/&lt;class&gt;/*.avi"] --> audit["audit_videos.py"]
  audit --> auditJson["data/video_audit.json"]
  rawVideos --> extract["extract_sequences.py"]
  extract --> seq["data/sequences/&lt;split&gt;/&lt;class&gt;/*.npy"]
  extract --> labels["data/labels.csv"]
  extract --> labelMap["data/label_map.json"]
  seq --> inspect["inspect_data.py"]
  inspect --> plots["data/plots/*.png"]
  seq --> clean["clean_data.py"]
  clean --> seqClean["pruned data/sequences"]
  clean --> labels
  seqClean --> build["build_split.py"]
  build --> splits["data/splits/X_*.npy y_*.npy"]
  splits --> summary["dataset_summary.py"]
  summary --> summaryCsv["data/dataset_summary.csv"]
```

## Key parameter choices (and rationale vs doc defaults)

- `SEQUENCE_LENGTH = 30` (same as doc).
- `OVERLAP = 20` (doc default 10) → step 10. Compensates for our shorter clips (50–75 frames at 25 fps) and yields ~3–5 sequences per clip.
- `MIN_VISIBILITY = 0.4` for the per-frame critical-joint check (doc default 0.5). Slightly more lenient because broadcast clips have small batters.
- `MediaPipe model_complexity` → use the heavy `pose_landmarker_heavy.task` already cached in `models/`. No frame mirror flip (doc mirrors for selfie cam — wrong for broadcast).
- Cleaning thresholds same as doc: motion 0.002–0.08, avg visibility ≥ 0.6.

## Step-by-step

### Step 0 — Folders + deps

1. Create `phase2_data/` package folder with empty `__init__.py`.
2. Create `data/sequences/`, `data/splits/`, `data/plots/`.
3. `pip install matplotlib` and re-pin [requirements.txt](requirements.txt) with `pip freeze`.

### Step 1 — `phase2_data/audit_videos.py`

Walk `data/raw_videos/<split>/<class>/*.avi`. For each video, run a video-mode `PoseLandmarker` over every frame and compute `total_frames, detected_frames, detection_rate, avg_visibility, fps, duration_sec, usable_sequences (= detected_frames // 30), verdict`. Aggregate per `(split, class)`. Write `data/video_audit.json`. Print per-class table — expect `lofted` and `straight` to flag as poor; that's known.

This is essentially the doc's `audit_videos.py` ported to the Tasks API and our nested folder layout. Drops emoji; keeps verdict thresholds.

### Step 2 — `phase2_data/extract_sequences.py`

Core pipeline. For each `(split, class, clip)`:

1. Open the `.avi`. Build a video-mode landmarker (one per process, reused across clips for speed).
2. For each frame, compute `timestamp_ms = int(frame_idx / fps * 1000)` and call `pose.detect_for_video(image, timestamp_ms)`.
3. Run the doc's `extract_keypoints(results)` adapted for Tasks API: returns `(132,)` or `None`. Reject frame if any of the 6 critical joints (wrists, shoulders, hips) has `presence/visibility < MIN_VISIBILITY`.
4. Slide a window of length 30 with step 10 over the kept frames, save each as `data/sequences/<split>/<class>/<clip_NNNN>_<seq_idx>.npy`.
5. Append a row `(filename, label, split)` to `data/labels.csv`.

Write `data/label_map.json` with the 10 classes alphabetised. Print per-class sequence counts at the end.

Exact label set (no inference from filename — the path tells us):
```python
CLASSES = ["cover", "defense", "flick", "hook", "late_cut",
           "lofted", "pull", "square_cut", "straight", "sweep"]
SPLITS  = ["train", "val", "test"]
```

### Step 3 — `phase2_data/inspect_data.py`

Port of the doc's script. Loads sequences from `data/sequences/train/<class>/`, plots:
- `class_distribution.png` — bar chart of train sequences per class with target line at 50.
- `trajectory_<class>.png` — one example per class showing X/Y of `left_wrist, right_wrist, left_shoulder, right_shoulder, left_hip, right_hip` over the 30 frames.

Also prints motion-score stats (mean/min/max/std) and lists the 10 lowest-motion sequences for visual review.

### Step 4 — `phase2_data/clean_data.py`

Iterate every sequence under `data/sequences/<split>/<class>/`. Reject if:
- shape != `(30, 132)`,
- contains NaN/Inf,
- motion score outside `[0.002, 0.08]`,
- avg visibility (col 3, 7, …, 131) < 0.6.

Move rejects to `data/sequences_backup/<split>/<class>/`. Rewrite `data/labels.csv` with kept rows only. Print per-reason removal counts.

Important: cleaning runs across all splits. We are not adding any sample; we are only filtering clearly broken ones, so no leakage risk.

### Step 5 — `phase2_data/build_split.py`

No sklearn `train_test_split` (we honour the existing folder split). Instead:

```python
for split in ("train", "val", "test"):
    X, y = [], []
    for class_name in CLASSES:
        for npy in sorted((SEQ_DIR/split/class_name).glob("*.npy")):
            X.append(np.load(npy))
            y.append(label_map[class_name])
    np.save(splits/f"X_{split}.npy", np.stack(X))
    np.save(splits/f"y_{split}.npy", np.array(y, dtype=np.int64))
```

Print per-split shapes and per-class counts so we can sanity-check class balance.

### Step 6 — `phase2_data/dataset_summary.py`

Read `data/labels.csv` + the six split arrays. Overwrite `data/dataset_summary.csv` with rows:
```
scope,        split, class_name, n_clips, n_sequences, mean_duration_s, mean_fps
phase1_clips, train, cover,      125,     ...
phase2_seqs,  train, cover,      ...,     ...
```

(We extend Phase 1's CSV rather than replacing it, so we keep the clip-level stats too.)

Also print the same info to stdout, and re-render `class_distribution.png` for the final cleaned dataset.

## What we are intentionally NOT doing in this phase

- **No augmentation.** The doc's mirror flip is risky for handedness on broadcast clips; the other augmentations (jitter / scale / time-warp) we'll only add if Phase 3's per-class accuracy is poor.
- **No cropping / person-detector pre-step.** Defer until Phase 3 confusion matrix shows `lofted` / `straight` underperforming.
- **No `live_recorder.py`.** We have 1,750 clips already.
- **No re-shuffling of train/val/test.** We respect the dataset's existing split.

## Risks and how the plan handles them

- **Low pose-detection on `lofted` / `straight` (20% in Phase 1 sample).** Mitigation: `OVERLAP=20` and `MIN_VISIBILITY=0.4` to keep more sequences. If a class still ends up with < 30 train sequences, Step 1's audit will flag it and we'll add the cropping pre-step before moving to Phase 3.
- **`detect_for_video` requires monotonic timestamps and one landmarker instance per video stream.** The extract script will create a fresh landmarker per video file (cheap, since the model file is already on disk).
- **Cleaning removes too much.** Rejects go to `data/sequences_backup/` (recoverable). If volume drops below the doc's "30 per class" floor, we'll loosen thresholds and rerun.
- **Clip-level vs sequence-level leakage.** Two sequences from the *same* clip will end up in the same split because the clip's split is fixed by the dataset's folder structure, not by our random sampling. Good — no leakage.

## Phase 2 checklist to tick when done

- [ ] `phase2_data/` populated with the 6 scripts above.
- [ ] `data/video_audit.json` produced; per-class detection rates known.
- [ ] `data/sequences/<split>/<class>/*.npy` populated.
- [ ] `data/labels.csv`, `data/label_map.json` written.
- [ ] `data/plots/class_distribution.png` and per-class trajectory PNGs saved.
- [ ] `data/splits/{X,y}_{train,val,test}.npy` saved with non-zero counts in every class.
- [ ] `data/dataset_summary.csv` shows ≥ 30 train sequences for every class.
- [ ] `requirements.txt` re-pinned with `matplotlib`.

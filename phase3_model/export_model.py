"""Verify the trained Phase 3 model artifacts are ready for inference."""
import json
import os

import torch

from phase3_model.model import CricketShotLSTM

MODEL_PATH = "models/shot_classifier.pt"
CONFIG_PATH = "models/shot_classifier_config.json"
LABEL_MAP_PATH = "data/label_map.json"


def verify_model() -> bool:
    device = torch.device("cpu")

    model = CricketShotLSTM.from_config(CONFIG_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}

    print("=" * 55)
    print("MODEL EXPORT VERIFICATION")
    print("=" * 55)
    print(f"Model file:  {MODEL_PATH} ({os.path.getsize(MODEL_PATH) / 1024:.1f} KB)")
    print(f"Config file: {CONFIG_PATH}")
    print(f"Parameters:  {model.count_parameters():,}")
    print(f"Classes:     {list(label_map.keys())}")

    dummy = torch.randn(1, 30, 132)
    with torch.no_grad():
        probs = model.predict_proba(dummy)

    predicted_class = int(probs.argmax().item())
    confidence = float(probs.max().item())
    print("\nDummy forward pass:")
    print(f"  Input shape:  {tuple(dummy.shape)}")
    print(f"  Output shape: {tuple(probs.shape)}")
    print(f"  Predicted:    {idx_to_label[predicted_class]} ({confidence * 100:.1f}%)")
    print(f"  Probs sum:    {probs.sum().item():.6f}")

    required_files = [
        MODEL_PATH,
        CONFIG_PATH,
        "models/training_history.json",
        "models/norm_mean.npy",
        "models/norm_std.npy",
        LABEL_MAP_PATH,
    ]
    print("\nRequired files for deployment:")
    all_present = True
    for filepath in required_files:
        exists = os.path.exists(filepath)
        print(f"  {'OK' if exists else 'MISSING'}  {filepath}")
        all_present = all_present and exists

    print("\nReady for live inference." if all_present else "\nSome files are missing. Re-run training.")
    print("=" * 55)
    return all_present


if __name__ == "__main__":
    verify_model()

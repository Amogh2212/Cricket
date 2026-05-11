# Cricket AI — Phase 3: Shot Classifier — Train the LSTM Model

> **Goal:** Train an LSTM neural network on your Phase 2 dataset to classify cricket shots, then run it live on your webcam in real time.  
> **Duration:** 2–3 weeks  
> **Difficulty:** Intermediate  
> **Prerequisite:** Phase 2 complete — `data/splits/` folder contains `X_train.npy`, `y_train.npy`, `X_val.npy`, `y_val.npy`, `X_test.npy`, `y_test.npy` and `data/label_map.json` exists.

---

## Table of Contents

1. [What You Will Build](#1-what-you-will-build)
2. [Core Concepts — LSTM, Sequences, and Classification](#2-core-concepts--lstm-sequences-and-classification)
3. [Updated Project Folder Structure](#3-updated-project-folder-structure)
4. [Step 1 — Install Phase 3 Dependencies](#4-step-1--install-phase-3-dependencies)
5. [Step 2 — Build the PyTorch Dataset and DataLoader](#5-step-2--build-the-pytorch-dataset-and-dataloader)
6. [Step 3 — Define the LSTM Model Architecture](#6-step-3--define-the-lstm-model-architecture)
7. [Step 4 — Write the Training Loop](#7-step-4--write-the-training-loop)
8. [Step 5 — Train the Model](#8-step-5--train-the-model)
9. [Step 6 — Evaluate on the Test Set](#9-step-6--evaluate-on-the-test-set)
10. [Step 7 — Plot Training Curves and Confusion Matrix](#10-step-7--plot-training-curves-and-confusion-matrix)
11. [Step 8 — Export and Verify the Saved Model](#11-step-8--export-and-verify-the-saved-model)
12. [Step 9 — Real-Time Live Inference](#12-step-9--real-time-live-inference)
13. [Step 10 — Tuning and Improving Accuracy](#13-step-10--tuning-and-improving-accuracy)
14. [Understanding What the Model Learns](#14-understanding-what-the-model-learns)
15. [Troubleshooting](#15-troubleshooting)
16. [Phase 3 Checklist](#16-phase-3-checklist)
17. [What Comes Next — Phase 4 Preview](#17-what-comes-next--phase-4-preview)

---

## 1. What You Will Build

By the end of Phase 3 you will have:

- A **trained LSTM model** (`models/shot_classifier.pt`) that classifies 8 cricket shots from keypoint sequences
- A **training history plot** showing loss and accuracy curves across epochs
- A **confusion matrix** showing which shots get confused with which
- A **test set evaluation report** with per-class precision, recall, and F1 score
- A **live inference script** — bat in front of your webcam and see the shot label appear on screen within 1 second of completing your swing
- A confidence threshold system that suppresses predictions when the model is unsure

This is the technical core of the entire project. Everything built in Phases 4–6 reads the output of this model.

---

## 2. Core Concepts — LSTM, Sequences, and Classification

### Why LSTM and not a simple feedforward network?

A **feedforward neural network** (standard MLP) treats each input independently. If you fed it a single frame of keypoints `(132,)`, it would try to classify the shot from a snapshot. The problem: a cover drive at frame 5 looks identical to a pull shot at frame 5 — arms raised, body leaning. There is no way to tell shots apart from a single instant.

An **LSTM (Long Short-Term Memory)** network is designed for sequential data. It reads your 30 frames one at a time, maintaining an internal memory (called the hidden state) that accumulates information about movement over time. By frame 30, the LSTM has "watched" the entire swing and its hidden state encodes the full trajectory — the arc of the wrists, the rotation of the hips, the weight transfer — everything that distinguishes one shot from another.

### How an LSTM processes a sequence

```
Input sequence shape:  (30, 132)
                        ↑    ↑
                     frames  features per frame

LSTM processes frame-by-frame:

Frame 1  →  [ LSTM cell ]  →  hidden state h1
Frame 2  →  [ LSTM cell ]  →  hidden state h2   (remembers h1)
Frame 3  →  [ LSTM cell ]  →  hidden state h3   (remembers h1, h2)
...
Frame 30 →  [ LSTM cell ]  →  hidden state h30  (remembers the full sequence)

h30  →  [ Linear layer ]  →  8 logits  →  softmax  →  probability per shot
```

The final hidden state `h30` is a compact summary of the entire swing — a vector of 128 numbers that encodes what shot was played. The linear layer maps this to 8 output values, one per shot class.

### What is classification?

Classification assigns an input to one of several discrete categories. Here the categories are your shot types: cover drive, pull shot, sweep, etc.

The model outputs a **probability distribution** over all 8 classes:

```
cover_drive:     0.82   ← predicted class (highest probability)
pull_shot:       0.07
straight_drive:  0.04
sweep:           0.03
cut_shot:        0.02
flick:           0.01
defend:          0.01
leave:           0.00
```

The class with the highest probability is the prediction. The **confidence** is that highest probability — if it is below a threshold (e.g. 0.60), you reject the prediction and show "Uncertain" instead of a wrong label.

### Loss function — Cross-Entropy

During training, the model's probability distribution is compared to the true label using **cross-entropy loss**. If the model assigns high probability to the correct class, loss is low. If it assigns high probability to the wrong class, loss is high. The training loop adjusts model weights to minimise this loss via gradient descent.

```
True label: cover_drive (class 0)
Model output: [0.82, 0.07, 0.04, 0.03, 0.02, 0.01, 0.01, 0.00]
Cross-entropy loss = -log(0.82) = 0.198   ← low, model is right

Model output: [0.10, 0.60, 0.15, 0.05, 0.05, 0.03, 0.01, 0.01]
Cross-entropy loss = -log(0.10) = 2.303   ← high, model is wrong
```

---

## 3. Updated Project Folder Structure

```
cricket-ai/
│
├── phase1_pose/                     ← Phase 1 (complete)
├── phase2_data/                     ← Phase 2 (complete)
│
├── phase3_model/                    ← NEW — Phase 3 scripts
│   ├── dataset.py                   ← Step 2: PyTorch Dataset class
│   ├── model.py                     ← Step 3: LSTM architecture
│   ├── train.py                     ← Steps 4–5: training loop + runner
│   ├── evaluate.py                  ← Step 6: test set evaluation
│   ├── plot_results.py              ← Step 7: training curves + confusion matrix
│   ├── export_model.py              ← Step 8: verify and package model
│   └── live_inference.py            ← Step 9: real-time webcam prediction
│
├── data/
│   ├── raw_videos/
│   ├── sequences/
│   ├── splits/
│   │   ├── X_train.npy   ← shape: (N_train, 30, 132)
│   │   ├── y_train.npy   ← shape: (N_train,)
│   │   ├── X_val.npy
│   │   ├── y_val.npy
│   │   ├── X_test.npy
│   │   └── y_test.npy
│   ├── label_map.json
│   └── dataset_summary.csv
│
├── models/                          ← NEW — trained model artifacts
│   ├── shot_classifier.pt           ← saved PyTorch model weights
│   ├── shot_classifier_config.json  ← model hyperparameters
│   └── training_history.json        ← loss/accuracy per epoch
│
├── outputs/                         ← NEW — evaluation plots
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── requirements.txt
└── README.md
```

Create new directories:

```bash
mkdir phase3_model models outputs
```

---

## 4. Step 1 — Install Phase 3 Dependencies

### Install PyTorch

Go to [pytorch.org/get-started](https://pytorch.org/get-started/locally/) and select your OS and hardware. For most users without a GPU, the CPU-only version is fine for this project.

**CPU only (works for everyone):**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**With NVIDIA GPU (faster training, optional):**

```bash
# Check your CUDA version first: nvidia-smi
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### Install other dependencies

```bash
pip install numpy scikit-learn matplotlib seaborn tqdm
```

### Verify PyTorch

```bash
python -c "
import torch
print('PyTorch version:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu')
"
```

### Update requirements.txt

```bash
pip freeze > requirements.txt
```

---

## 5. Step 2 — Build the PyTorch Dataset and DataLoader

PyTorch uses a `Dataset` class to wrap your data and a `DataLoader` to feed it to the model in batches during training. This separation keeps your training code clean and reusable.

Create `phase3_model/dataset.py`:

```python
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import json
import os


class CricketShotDataset(Dataset):
    """
    PyTorch Dataset for cricket shot keypoint sequences.

    Each item is:
      X: FloatTensor of shape (SEQUENCE_LENGTH, NUM_FEATURES)  →  (30, 132)
      y: LongTensor scalar  →  integer class label

    Args:
        X_path: path to .npy file with sequences, shape (N, 30, 132)
        y_path: path to .npy file with labels,    shape (N,)
        normalise: if True, apply per-feature z-score normalisation
        stats: (mean, std) tuple for normalisation — computed from train set
               and applied to val/test sets. None = compute from this split.
    """

    def __init__(self,
                 X_path: str,
                 y_path: str,
                 normalise: bool = True,
                 stats: tuple = None):

        self.X_raw = np.load(X_path).astype(np.float32)  # (N, 30, 132)
        self.y     = np.load(y_path).astype(np.int64)    # (N,)

        assert len(self.X_raw) == len(self.y), \
            f"X and y length mismatch: {len(self.X_raw)} vs {len(self.y)}"

        self.normalise = normalise

        if normalise:
            if stats is None:
                # Compute stats from this split (use only for training set)
                self.mean = self.X_raw.mean(axis=(0, 1), keepdims=True)  # (1,1,132)
                self.std  = self.X_raw.std(axis=(0, 1),  keepdims=True)  # (1,1,132)
                self.std  = np.where(self.std == 0, 1.0, self.std)       # avoid div/0
            else:
                self.mean, self.std = stats

            self.X = (self.X_raw - self.mean) / self.std
        else:
            self.X = self.X_raw

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple:
        x = torch.from_numpy(self.X[idx])    # (30, 132)
        y = torch.tensor(self.y[idx])        # scalar
        return x, y

    def get_stats(self) -> tuple:
        """Return (mean, std) for use with val/test datasets."""
        return self.mean, self.std


def build_dataloaders(splits_dir: str,
                      batch_size: int = 32,
                      normalise: bool = True,
                      num_workers: int = 0) -> tuple:
    """
    Build train, val, and test DataLoaders.

    Returns: (train_loader, val_loader, test_loader, train_dataset)
    The train_dataset is returned so you can access normalisation stats.
    """
    X_train_path = os.path.join(splits_dir, "X_train.npy")
    y_train_path = os.path.join(splits_dir, "y_train.npy")
    X_val_path   = os.path.join(splits_dir, "X_val.npy")
    y_val_path   = os.path.join(splits_dir, "y_val.npy")
    X_test_path  = os.path.join(splits_dir, "X_test.npy")
    y_test_path  = os.path.join(splits_dir, "y_test.npy")

    # Build training dataset first to get normalisation stats
    train_dataset = CricketShotDataset(X_train_path, y_train_path,
                                       normalise=normalise)

    # Apply training stats to val and test (never recompute on val/test)
    stats = train_dataset.get_stats() if normalise else None

    val_dataset  = CricketShotDataset(X_val_path,  y_val_path,
                                      normalise=normalise, stats=stats)
    test_dataset = CricketShotDataset(X_test_path, y_test_path,
                                      normalise=normalise, stats=stats)

    train_loader = DataLoader(train_dataset,
                              batch_size=batch_size,
                              shuffle=True,           # shuffle each epoch
                              num_workers=num_workers,
                              pin_memory=True)

    val_loader   = DataLoader(val_dataset,
                              batch_size=batch_size,
                              shuffle=False,
                              num_workers=num_workers)

    test_loader  = DataLoader(test_dataset,
                              batch_size=batch_size,
                              shuffle=False,
                              num_workers=num_workers)

    print(f"DataLoaders built:")
    print(f"  Train: {len(train_dataset)} samples  |  {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples    |  {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples   |  {len(test_loader)} batches")
    print(f"  Batch size: {batch_size}")
    print(f"  Normalisation: {normalise}")

    return train_loader, val_loader, test_loader, train_dataset


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    loaders = build_dataloaders("data/splits", batch_size=16)
    train_loader = loaders[0]

    X_batch, y_batch = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"  X shape: {X_batch.shape}   dtype: {X_batch.dtype}")
    print(f"  y shape: {y_batch.shape}   dtype: {y_batch.dtype}")
    print(f"  y values: {y_batch.tolist()}")
```

Run to verify:

```bash
python phase3_model/dataset.py
```

You should see something like:

```
DataLoaders built:
  Train: 560 samples  |  18 batches
  Val:   120 samples  |  4 batches
  Test:  120 samples  |  4 batches

Sample batch:
  X shape: torch.Size([16, 30, 132])   dtype: torch.float32
  y shape: torch.Size([16])            dtype: torch.int64
```

### Why normalise?

Raw keypoint values have different scales. X and Y coordinates are between 0 and 1. Z (depth) is between roughly -1 and 1. Visibility scores are also 0 to 1. Without normalisation, the model treats larger-valued features as more important, even if they carry less information. Z-score normalisation brings all features to mean ≈ 0 and std ≈ 1, giving each feature equal initial weight.

---

## 6. Step 3 — Define the LSTM Model Architecture

Create `phase3_model/model.py`:

```python
import torch
import torch.nn as nn
import json


class CricketShotLSTM(nn.Module):
    """
    LSTM-based classifier for cricket shot sequences.

    Architecture:
        Input:      (batch, seq_len, input_size)  →  (B, 30, 132)
        LSTM:       2 stacked layers, hidden_size=128, bidirectional=False
        Dropout:    applied between LSTM and classifier head
        LayerNorm:  stabilises training
        Linear:     128 → num_classes (8)
        Output:     (batch, num_classes) — raw logits (no softmax here)

    Why this architecture:
        - 2 LSTM layers: enough capacity to learn complex swing patterns
          without overfitting on a small dataset
        - hidden_size=128: balances expressiveness and training speed on CPU
        - Dropout(0.3): regularisation to prevent overfitting
        - LayerNorm: helps gradients flow, speeds up convergence
        - We return logits (not softmax) because CrossEntropyLoss
          applies log-softmax internally — more numerically stable
    """

    def __init__(self,
                 input_size:  int = 132,
                 hidden_size: int = 128,
                 num_layers:  int = 2,
                 num_classes: int = 8,
                 dropout:     float = 0.3):
        super().__init__()

        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.num_classes = num_classes
        self.dropout_p   = dropout

        # ── LSTM ──────────────────────────────────────────────────────────────
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,          # input shape: (batch, seq, features)
            dropout     = dropout if num_layers > 1 else 0.0,
        )

        # ── Normalisation + Dropout ───────────────────────────────────────────
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout    = nn.Dropout(dropout)

        # ── Classifier head ───────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)  →  e.g. (32, 30, 132)
        Returns:
            logits: (batch, num_classes)     →  e.g. (32, 8)
        """
        # Pass through LSTM
        # lstm_out: (batch, seq_len, hidden_size) — output at every timestep
        # (h_n, c_n): final hidden and cell states
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use only the output at the LAST timestep (the final frame)
        # This is the LSTM's summary of the entire sequence.
        last_out = lstm_out[:, -1, :]       # (batch, hidden_size)

        # Normalise and apply dropout
        last_out = self.layer_norm(last_out)
        last_out = self.dropout(last_out)

        # Classify
        logits = self.classifier(last_out)  # (batch, num_classes)
        return logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities instead of raw logits."""
        with torch.no_grad():
            logits = self.forward(x)
            return torch.softmax(logits, dim=-1)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def save_config(self, path: str):
        config = {
            "input_size":  self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers":  self.num_layers,
            "num_classes": self.num_classes,
            "dropout":     self.dropout_p,
        }
        with open(path, "w") as f:
            json.dump(config, f, indent=2)

    @classmethod
    def from_config(cls, config_path: str) -> "CricketShotLSTM":
        with open(config_path) as f:
            config = json.load(f)
        return cls(**config)


# ── Sanity check ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = CricketShotLSTM(
        input_size  = 132,
        hidden_size = 128,
        num_layers  = 2,
        num_classes = 8,
        dropout     = 0.3
    )

    print("Model architecture:")
    print(model)
    print(f"\nTotal trainable parameters: {model.count_parameters():,}")

    # Dummy forward pass
    dummy_input  = torch.randn(16, 30, 132)   # batch=16, seq=30, features=132
    dummy_output = model(dummy_input)
    print(f"\nForward pass:")
    print(f"  Input shape:  {dummy_input.shape}")
    print(f"  Output shape: {dummy_output.shape}")
    print(f"  Output (first sample): {dummy_output[0].detach().numpy().round(3)}")

    # Probabilities
    probs = model.predict_proba(dummy_input)
    print(f"  Probabilities sum (should be 1.0): {probs[0].sum().item():.6f}")
```

Run to verify:

```bash
python phase3_model/model.py
```

Expected output:

```
Total trainable parameters: 127,368

Forward pass:
  Input shape:  torch.Size([16, 30, 132])
  Output shape: torch.Size([16, 8])
  Probabilities sum (should be 1.0): 1.000000
```

### Architecture decision guide

| Hyperparameter | Default | Try lower if | Try higher if |
|---|---|---|---|
| `hidden_size` | 128 | Overfitting | Underfitting / complex shots |
| `num_layers` | 2 | Overfitting on small dataset | 3+ if accuracy plateaus |
| `dropout` | 0.3 | Underfitting | Overfitting (val loss rising) |
| `input_size` | 132 | — | Fixed by data |
| `num_classes` | 8 | — | Fixed by shot types |

---

## 7. Step 4 — Write the Training Loop

The training loop is the engine that updates the model's weights over many epochs. This script contains the core training and validation functions used by `train.py`.

Create `phase3_model/train.py`:

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import json
import os
import time
from tqdm import tqdm

from phase3_model.dataset import build_dataloaders
from phase3_model.model   import CricketShotLSTM


# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    # Paths
    "splits_dir":      "data/splits",
    "label_map_path":  "data/label_map.json",
    "model_save_path": "models/shot_classifier.pt",
    "config_save_path":"models/shot_classifier_config.json",
    "history_path":    "models/training_history.json",

    # Model
    "input_size":   132,
    "hidden_size":  128,
    "num_layers":   2,
    "num_classes":  8,
    "dropout":      0.3,

    # Training
    "epochs":       80,
    "batch_size":   32,
    "learning_rate":0.001,
    "weight_decay": 1e-4,     # L2 regularisation
    "patience":     15,       # early stopping — stop if no improvement for N epochs
    "min_delta":    0.001,    # minimum improvement to count as progress

    # Hardware
    "num_workers":  0,        # 0 = main process (safe on Windows)
    "normalise":    True,
    "seed":         42,
}


def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model:     nn.Module,
                    loader:    DataLoader,
                    criterion: nn.Module,
                    optimiser: optim.Optimizer,
                    device:    torch.device,
                    scaler=None) -> tuple:
    """
    Run one training epoch.
    Returns: (avg_loss, accuracy)
    """
    model.train()
    total_loss    = 0.0
    correct       = 0
    total_samples = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimiser.zero_grad()

        # Forward pass
        logits = model(X_batch)                         # (B, num_classes)
        loss   = criterion(logits, y_batch)

        # Backward pass
        loss.backward()

        # Gradient clipping — prevents exploding gradients in LSTM
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimiser.step()

        # Accumulate stats
        total_loss    += loss.item() * len(y_batch)
        preds          = logits.argmax(dim=1)
        correct       += (preds == y_batch).sum().item()
        total_samples += len(y_batch)

    return total_loss / total_samples, correct / total_samples


@torch.no_grad()
def validate(model:     nn.Module,
             loader:    DataLoader,
             criterion: nn.Module,
             device:    torch.device) -> tuple:
    """
    Run evaluation on val or test set.
    Returns: (avg_loss, accuracy)
    """
    model.eval()
    total_loss    = 0.0
    correct       = 0
    total_samples = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        logits = model(X_batch)
        loss   = criterion(logits, y_batch)

        total_loss    += loss.item() * len(y_batch)
        preds          = logits.argmax(dim=1)
        correct       += (preds == y_batch).sum().item()
        total_samples += len(y_batch)

    return total_loss / total_samples, correct / total_samples


class EarlyStopping:
    """
    Stop training if val_loss does not improve by min_delta for `patience` epochs.
    Saves the best model weights automatically.
    """
    def __init__(self, patience: int, min_delta: float, save_path: str):
        self.patience   = patience
        self.min_delta  = min_delta
        self.save_path  = save_path
        self.best_loss  = float("inf")
        self.counter    = 0
        self.best_epoch = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Returns True if training should stop."""
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.counter    = 0
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.save_path)
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def main():
    set_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ── Load label map ────────────────────────────────────────────────────────
    with open(CONFIG["label_map_path"]) as f:
        label_map = json.load(f)
    num_classes = len(label_map)
    CONFIG["num_classes"] = num_classes
    print(f"Shot classes ({num_classes}): {list(label_map.keys())}")

    # ── DataLoaders ───────────────────────────────────────────────────────────
    train_loader, val_loader, _, train_dataset = build_dataloaders(
        splits_dir  = CONFIG["splits_dir"],
        batch_size  = CONFIG["batch_size"],
        normalise   = CONFIG["normalise"],
        num_workers = CONFIG["num_workers"],
    )

    # Save normalisation stats alongside model for use in live inference
    if CONFIG["normalise"]:
        mean, std = train_dataset.get_stats()
        np.save("models/norm_mean.npy", mean)
        np.save("models/norm_std.npy",  std)
        print("Normalisation stats saved to models/")

    # ── Model ─────────────────────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    model = CricketShotLSTM(
        input_size  = CONFIG["input_size"],
        hidden_size = CONFIG["hidden_size"],
        num_layers  = CONFIG["num_layers"],
        num_classes = CONFIG["num_classes"],
        dropout     = CONFIG["dropout"],
    ).to(device)

    model.save_config(CONFIG["config_save_path"])
    print(f"\nModel parameters: {model.count_parameters():,}")

    # ── Loss, optimiser, scheduler ────────────────────────────────────────────
    criterion  = nn.CrossEntropyLoss(label_smoothing=0.1)
    # label_smoothing=0.1: prevents overconfident predictions, improves generalisation

    optimiser  = optim.AdamW(
        model.parameters(),
        lr           = CONFIG["learning_rate"],
        weight_decay = CONFIG["weight_decay"],
    )

    # Reduce learning rate when validation loss plateaus
    scheduler  = optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="min", factor=0.5, patience=7, verbose=True
    )

    early_stop = EarlyStopping(
        patience  = CONFIG["patience"],
        min_delta = CONFIG["min_delta"],
        save_path = CONFIG["model_save_path"],
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    history = {
        "train_loss": [], "train_acc": [],
        "val_loss":   [], "val_acc":   [],
        "lr":         []
    }

    print(f"\n{'─'*65}")
    print(f"  Starting training: {CONFIG['epochs']} epochs, "
          f"batch_size={CONFIG['batch_size']}, lr={CONFIG['learning_rate']}")
    print(f"{'─'*65}")
    print(f"{'Epoch':>6}  {'T-Loss':>8}  {'T-Acc':>7}  "
          f"{'V-Loss':>8}  {'V-Acc':>7}  {'LR':>9}  {'Status':>12}")
    print(f"{'─'*65}")

    start_time = time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimiser, device
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimiser.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        should_stop = early_stop.step(val_loss, model, epoch)

        # Print progress every epoch
        status = "✅ best" if early_stop.counter == 0 else f"patience {early_stop.counter}/{CONFIG['patience']}"
        print(f"{epoch:>6}  {train_loss:>8.4f}  {train_acc*100:>6.2f}%  "
              f"{val_loss:>8.4f}  {val_acc*100:>6.2f}%  "
              f"{current_lr:>9.6f}  {status}")

        if should_stop:
            print(f"\n  Early stopping at epoch {epoch}. "
                  f"Best model was at epoch {early_stop.best_epoch}.")
            break

    elapsed = time.time() - start_time
    print(f"\n  Training complete in {elapsed:.1f}s")
    print(f"  Best val loss: {early_stop.best_loss:.4f}  at epoch {early_stop.best_epoch}")
    print(f"  Best model saved: {CONFIG['model_save_path']}")

    # Save history
    with open(CONFIG["history_path"], "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Training history saved: {CONFIG['history_path']}")


if __name__ == "__main__":
    main()
```

---

## 8. Step 5 — Train the Model

Run training:

```bash
python -m phase3_model.train
```

> **Note:** Use `-m phase3_model.train` (module syntax) so Python resolves the imports inside the `phase3_model/` package correctly. Make sure you are in the `cricket-ai/` root directory.

Add an `__init__.py` file to make the folder a Python package:

```bash
touch phase3_model/__init__.py
```

### What to watch during training

A healthy training run looks like this:

```
 Epoch  T-Loss    T-Acc     V-Loss    V-Acc        LR        Status
─────────────────────────────────────────────────────────────────────
     1  1.8923   31.25%    1.9102   28.33%  0.001000    patience 1/15
     5  1.2341   62.50%    1.3104   58.33%  0.001000    patience 1/15
    10  0.8201   76.79%    0.9034   72.50%  0.001000    ✅ best
    20  0.4512   87.50%    0.5823   83.33%  0.001000    ✅ best
    35  0.2934   92.86%    0.4201   87.50%  0.000500    ✅ best
    50  0.2105   95.54%    0.3981   89.17%  0.000500    ✅ best
    65  0.1903   96.43%    0.4102   88.33%  0.000250    patience 7/15
    80  0.1821   97.32%    0.4312   87.50%  0.000125    patience 14/15
    81  Early stopping. Best model at epoch 67.
```

### Healthy vs. problematic patterns

| Pattern | Meaning | Fix |
|---|---|---|
| Both losses drop together | Good convergence | Nothing |
| Val loss rises while train loss drops | Overfitting | Increase dropout, add more data |
| Both losses plateau early (epoch 10–15) | Learning rate too high or too low | Try `lr=0.0001` or `lr=0.005` |
| Val acc never exceeds 50% | Data quality issue | Go back to Phase 2, clean dataset |
| Loss is NaN from epoch 1 | Exploding gradient | Already handled by clip_grad_norm, check data for NaN |
| Very slow convergence | Model too large for data size | Reduce `hidden_size` to 64 |

### Expected training time

| Hardware | Approximate time (80 epochs, 800 samples) |
|---|---|
| CPU only (modern laptop) | 3–8 minutes |
| CPU only (older laptop) | 10–20 minutes |
| NVIDIA GPU (any) | Under 1 minute |

---

## 9. Step 6 — Evaluate on the Test Set

The test set has never been seen during training or hyperparameter selection. It gives you an honest estimate of real-world accuracy.

Create `phase3_model/evaluate.py`:

```python
import torch
import torch.nn as nn
import numpy as np
import json
import os
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, f1_score)

from phase3_model.dataset import CricketShotDataset
from phase3_model.model   import CricketShotLSTM
from torch.utils.data     import DataLoader


MODEL_PATH      = "models/shot_classifier.pt"
CONFIG_PATH     = "models/shot_classifier_config.json"
LABEL_MAP_PATH  = "data/label_map.json"
NORM_MEAN_PATH  = "models/norm_mean.npy"
NORM_STD_PATH   = "models/norm_std.npy"
REPORT_PATH     = "outputs/classification_report.txt"

SPLITS_DIR      = "data/splits"
BATCH_SIZE      = 32


def load_model(model_path, config_path, device):
    model = CricketShotLSTM.from_config(config_path)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on: {device}\n")

    # ── Load label map ────────────────────────────────────────────────────────
    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}
    class_names  = [idx_to_label[i] for i in range(len(label_map))]

    # ── Load normalisation stats ───────────────────────────────────────────────
    norm_mean = np.load(NORM_MEAN_PATH)
    norm_std  = np.load(NORM_STD_PATH)

    # ── Load test dataset ─────────────────────────────────────────────────────
    test_dataset = CricketShotDataset(
        X_path    = os.path.join(SPLITS_DIR, "X_test.npy"),
        y_path    = os.path.join(SPLITS_DIR, "y_test.npy"),
        normalise = True,
        stats     = (norm_mean, norm_std)
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # ── Load model ────────────────────────────────────────────────────────────
    model = load_model(MODEL_PATH, CONFIG_PATH, device)
    print(f"Model loaded: {MODEL_PATH}")
    print(f"Parameters: {model.count_parameters():,}\n")

    # ── Run inference on entire test set ──────────────────────────────────────
    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            logits  = model(X_batch)
            probs   = torch.softmax(logits, dim=-1)
            preds   = logits.argmax(dim=-1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs  = np.array(all_probs)

    # ── Metrics ───────────────────────────────────────────────────────────────
    accuracy  = accuracy_score(all_labels, all_preds)
    f1_macro  = f1_score(all_labels, all_preds, average="macro")
    f1_weighted = f1_score(all_labels, all_preds, average="weighted")

    report    = classification_report(all_labels, all_preds,
                                      target_names=class_names, digits=4)

    print("═" * 60)
    print("  TEST SET EVALUATION RESULTS")
    print("═" * 60)
    print(f"  Overall accuracy:    {accuracy * 100:.2f}%")
    print(f"  Macro F1 score:      {f1_macro:.4f}")
    print(f"  Weighted F1 score:   {f1_weighted:.4f}")
    print(f"\n  Per-class report:")
    print(report)

    # ── Confidence analysis ───────────────────────────────────────────────────
    max_probs  = all_probs.max(axis=1)
    print(f"  Confidence (max prob) on test set:")
    print(f"    Mean confidence:   {max_probs.mean():.4f}")
    print(f"    Correct preds:     "
          f"{max_probs[all_preds == all_labels].mean():.4f}  (avg confidence on correct)")
    print(f"    Wrong preds:       "
          f"{max_probs[all_preds != all_labels].mean():.4f}  (avg confidence on wrong)")

    # ── Threshold analysis ────────────────────────────────────────────────────
    print(f"\n  Effect of confidence threshold on accuracy:")
    print(f"    {'Threshold':>10}  {'Coverage':>10}  {'Accuracy':>10}")
    for threshold in [0.0, 0.50, 0.60, 0.70, 0.80, 0.90]:
        mask     = max_probs >= threshold
        if mask.sum() == 0:
            continue
        covered  = mask.mean() * 100
        thresh_acc = accuracy_score(all_labels[mask], all_preds[mask]) * 100
        print(f"    {threshold:>10.2f}  {covered:>9.1f}%  {thresh_acc:>9.2f}%")

    # ── Save report ───────────────────────────────────────────────────────────
    os.makedirs("outputs", exist_ok=True)
    with open(REPORT_PATH, "w") as f:
        f.write(f"Overall accuracy: {accuracy*100:.2f}%\n")
        f.write(f"Macro F1:         {f1_macro:.4f}\n")
        f.write(f"Weighted F1:      {f1_weighted:.4f}\n\n")
        f.write(report)

    print(f"\n  Report saved: {REPORT_PATH}")
    print("═" * 60)

    return all_labels, all_preds, class_names


if __name__ == "__main__":
    main()
```

Run it:

```bash
python -m phase3_model.evaluate
```

### Interpreting results

| Metric | Below target | Good | Excellent |
|---|---|---|---|
| Overall accuracy | < 70% | 80–89% | 90%+ |
| Macro F1 | < 0.65 | 0.78–0.88 | 0.90+ |
| Avg confidence (correct preds) | < 0.70 | 0.80–0.90 | 0.90+ |
| Avg confidence (wrong preds) | > 0.70 | 0.50–0.65 | < 0.50 |

The confidence gap between correct and wrong predictions is crucial for the live inference threshold. You want the model to be uncertain when it is wrong — then rejecting low-confidence predictions will prevent false labels from appearing on screen during the live game.

---

## 10. Step 7 — Plot Training Curves and Confusion Matrix

Create `phase3_model/plot_results.py`:

```python
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import json
import os
from sklearn.metrics import confusion_matrix

from phase3_model.evaluate import main as run_evaluation


HISTORY_PATH = "models/training_history.json"
OUTPUT_DIR   = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_training_curves(history: dict):
    """Plot train/val loss and accuracy over epochs side by side."""
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Cricket AI — Training History", fontsize=14, fontweight="bold")

    # ── Loss ──────────────────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], label="Train loss",
            color="#2196F3", linewidth=2)
    ax.plot(epochs, history["val_loss"],   label="Val loss",
            color="#FF5722", linewidth=2)
    best_epoch = np.argmin(history["val_loss"]) + 1
    best_loss  = min(history["val_loss"])
    ax.axvline(best_epoch, color="green", linestyle="--",
               alpha=0.7, label=f"Best epoch ({best_epoch})")
    ax.scatter([best_epoch], [best_loss], color="green", zorder=5, s=80)
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.3f"))

    # ── Accuracy ──────────────────────────────────────────────────────────────
    ax = axes[1]
    train_pct = [a * 100 for a in history["train_acc"]]
    val_pct   = [a * 100 for a in history["val_acc"]]
    ax.plot(epochs, train_pct, label="Train acc",
            color="#2196F3", linewidth=2)
    ax.plot(epochs, val_pct,   label="Val acc",
            color="#FF5722", linewidth=2)
    best_val_acc = max(val_pct)
    ax.axhline(best_val_acc, color="green", linestyle="--",
               alpha=0.7, label=f"Best val acc ({best_val_acc:.1f}%)")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/training_curves.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.show()


def plot_confusion_matrix(y_true: np.ndarray,
                           y_pred: np.ndarray,
                           class_names: list):
    """
    Plot a normalised confusion matrix.
    Diagonal = correct predictions.
    Off-diagonal = misclassifications.
    """
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Cricket AI — Confusion Matrix", fontsize=14, fontweight="bold")

    for ax, data, title, fmt in [
        (axes[0], cm,      "Raw counts",          "d"),
        (axes[1], cm_norm, "Normalised (per row)", ".2f"),
    ]:
        sns.heatmap(
            data,
            annot      = True,
            fmt        = fmt,
            cmap       = "Blues",
            xticklabels= class_names,
            yticklabels= class_names,
            ax         = ax,
            linewidths = 0.5,
            cbar_kws   = {"shrink": 0.8},
            vmin       = 0,
            vmax       = (1.0 if fmt == ".2f" else None),
        )
        ax.set_title(title)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=9)
        plt.setp(ax.get_yticklabels(), rotation=0,  fontsize=9)

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/confusion_matrix.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.show()


def main():
    # Training curves
    with open(HISTORY_PATH) as f:
        history = json.load(f)
    plot_training_curves(history)

    # Confusion matrix (runs evaluation to get predictions)
    print("\nRunning evaluation for confusion matrix...")
    y_true, y_pred, class_names = run_evaluation()
    plot_confusion_matrix(y_true, y_pred, class_names)


if __name__ == "__main__":
    main()
```

Install seaborn:

```bash
pip install seaborn
```

Run it:

```bash
python -m phase3_model.plot_results
```

### Reading the confusion matrix

```
                  Predicted →
               cover  pull  sweep  cut  ...
Actual ↓
cover_drive  [  45     2     1     0  ]   ← 45 correct, 3 wrong
pull_shot    [   1    42     0     2  ]
sweep        [   0     0    44     1  ]
cut_shot     [   0     3     0    41  ]
```

- **Diagonal values** = correct predictions. Aim for high numbers here.
- **Off-diagonal values** = confusions. If pull_shot and cut_shot are often confused, it means their keypoint trajectories look similar. Fix by collecting more diverse samples of those shots.

---

## 11. Step 8 — Export and Verify the Saved Model

Verify the saved model loads correctly and package everything needed for deployment.

Create `phase3_model/export_model.py`:

```python
import torch
import numpy as np
import json
import os

from phase3_model.model import CricketShotLSTM


def verify_model():
    """Load the saved model and run a dummy forward pass to confirm it works."""
    MODEL_PATH  = "models/shot_classifier.pt"
    CONFIG_PATH = "models/shot_classifier_config.json"
    LABEL_MAP   = "data/label_map.json"

    device = torch.device("cpu")

    # Load model
    model = CricketShotLSTM.from_config(CONFIG_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with open(LABEL_MAP) as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}

    print("═" * 55)
    print("  MODEL EXPORT VERIFICATION")
    print("═" * 55)
    print(f"  Model file:     {MODEL_PATH}  ({os.path.getsize(MODEL_PATH) / 1024:.1f} KB)")
    print(f"  Config file:    {CONFIG_PATH}")
    print(f"  Parameters:     {model.count_parameters():,}")
    print(f"  Classes:        {list(label_map.keys())}")

    # Dummy inference
    dummy = torch.randn(1, 30, 132)
    with torch.no_grad():
        probs = model.predict_proba(dummy)

    predicted_class = probs.argmax().item()
    confidence      = probs.max().item()

    print(f"\n  Dummy forward pass:")
    print(f"    Input shape:  {dummy.shape}")
    print(f"    Output shape: {probs.shape}")
    print(f"    Predicted:    {idx_to_label[predicted_class]} ({confidence*100:.1f}% confidence)")
    print(f"    Probs sum:    {probs.sum().item():.6f}  (should be 1.0)")

    # Check all required files exist
    required_files = [
        "models/shot_classifier.pt",
        "models/shot_classifier_config.json",
        "models/training_history.json",
        "models/norm_mean.npy",
        "models/norm_std.npy",
        "data/label_map.json",
    ]
    print(f"\n  Required files for deployment:")
    all_present = True
    for filepath in required_files:
        exists = os.path.exists(filepath)
        status = "✅" if exists else "❌ MISSING"
        print(f"    {status}  {filepath}")
        if not exists:
            all_present = False

    print(f"\n  {'✅ All files present. Ready for live inference.' if all_present else '❌ Some files missing. Re-run training.'}")
    print("═" * 55)


if __name__ == "__main__":
    verify_model()
```

Run it:

```bash
python -m phase3_model.export_model
```

---

## 12. Step 9 — Real-Time Live Inference

This is the payoff script. It opens your webcam, collects 30 frames of keypoints, runs the model, and overlays the predicted shot on screen. The whole loop repeats every second.

Create `phase3_model/live_inference.py`:

```python
import cv2
import mediapipe as mp
import numpy as np
import torch
import json
import collections
import time
import os

from phase3_model.model import CricketShotLSTM

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH      = "models/shot_classifier.pt"
CONFIG_PATH     = "models/shot_classifier_config.json"
LABEL_MAP_PATH  = "data/label_map.json"
NORM_MEAN_PATH  = "models/norm_mean.npy"
NORM_STD_PATH   = "models/norm_std.npy"

SEQUENCE_LENGTH      = 30
CONFIDENCE_THRESHOLD = 0.60    # Suppress predictions below this
SMOOTHING_WINDOW     = 5       # Number of recent predictions to smooth over

# Colour scheme per shot type — used for overlay colour
SHOT_COLOURS = {
    "cover_drive":    (66,  135, 245),   # blue
    "pull_shot":      (245, 66,  66),    # red
    "straight_drive": (66,  245, 135),   # green
    "sweep":          (245, 200, 66),    # yellow
    "cut_shot":       (200, 66,  245),   # purple
    "flick":          (66,  220, 245),   # cyan
    "defend":         (245, 130, 66),    # orange
    "leave":          (180, 180, 180),   # grey
}

mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles  = mp.solutions.drawing_styles


# ── Load resources ────────────────────────────────────────────────────────────
def load_resources():
    device = torch.device("cpu")   # CPU is fine for inference

    model = CricketShotLSTM.from_config(CONFIG_PATH)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    with open(LABEL_MAP_PATH) as f:
        label_map = json.load(f)
    idx_to_label = {v: k for k, v in label_map.items()}

    norm_mean = np.load(NORM_MEAN_PATH)
    norm_std  = np.load(NORM_STD_PATH)

    return model, idx_to_label, norm_mean, norm_std, device


def extract_keypoints(results) -> np.ndarray | None:
    if not results.pose_landmarks:
        return None
    return np.array(
        [[lm.x, lm.y, lm.z, lm.visibility]
         for lm in results.pose_landmarks.landmark]
    ).flatten().astype(np.float32)


def normalise_sequence(seq: np.ndarray,
                        mean: np.ndarray,
                        std:  np.ndarray) -> np.ndarray:
    return (seq - mean.squeeze()) / std.squeeze()


@torch.no_grad()
def predict(model:        CricketShotLSTM,
            sequence:     np.ndarray,
            mean:         np.ndarray,
            std:          np.ndarray,
            idx_to_label: dict,
            device:       torch.device) -> tuple:
    """
    Run inference on a (30, 132) keypoint sequence.
    Returns: (label_string, confidence_float, full_probs_array)
    """
    seq_norm = normalise_sequence(sequence, mean, std)
    tensor   = torch.from_numpy(seq_norm).unsqueeze(0).to(device)  # (1, 30, 132)
    probs    = model.predict_proba(tensor).squeeze(0).numpy()       # (num_classes,)
    top_idx  = int(probs.argmax())
    return idx_to_label[top_idx], float(probs[top_idx]), probs


def draw_overlay(frame:       np.ndarray,
                 label:       str,
                 confidence:  float,
                 probs:       np.ndarray,
                 idx_to_label:dict,
                 fps:         float,
                 buffer_len:  int):
    h, w = frame.shape[:2]

    # ── Top banner ────────────────────────────────────────────────────────────
    banner = frame.copy()
    cv2.rectangle(banner, (0, 0), (w, 90), (0, 0, 0), -1)
    cv2.addWeighted(banner, 0.55, frame, 0.45, 0, frame)

    colour = SHOT_COLOURS.get(label, (255, 255, 255))

    # Shot label
    if confidence >= CONFIDENCE_THRESHOLD:
        display_label = label.replace("_", " ").upper()
        cv2.putText(frame, display_label, (15, 55),
                    cv2.FONT_HERSHEY_DUPLEX, 1.6, colour, 3)
        cv2.putText(frame, f"{confidence*100:.1f}%", (15, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
    else:
        cv2.putText(frame, "...", (15, 55),
                    cv2.FONT_HERSHEY_DUPLEX, 1.6, (150, 150, 150), 3)
        cv2.putText(frame, f"low confidence ({confidence*100:.1f}%)", (15, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 1)

    # FPS counter
    cv2.putText(frame, f"FPS: {int(fps)}", (w - 110, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    # ── Frame buffer progress bar ─────────────────────────────────────────────
    bar_w   = int((buffer_len / SEQUENCE_LENGTH) * (w - 20))
    cv2.rectangle(frame, (10, h - 22), (w - 10, h - 8), (40, 40, 40), -1)
    cv2.rectangle(frame, (10, h - 22), (10 + bar_w, h - 8), (100, 200, 100), -1)
    cv2.putText(frame, f"Buffer: {buffer_len}/{SEQUENCE_LENGTH}",
                (12, h - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)

    # ── Probability bars (right side) ─────────────────────────────────────────
    panel_x = w - 220
    cv2.rectangle(frame, (panel_x - 10, 95), (w - 5, 95 + 25 * len(idx_to_label) + 10),
                  (0, 0, 0), -1)

    for i, (idx, shot_label) in enumerate(sorted(idx_to_label.items())):
        prob   = float(probs[idx]) if probs is not None else 0.0
        bar_len = int(prob * 180)
        y_pos  = 110 + i * 25
        shot_colour = SHOT_COLOURS.get(shot_label, (180, 180, 180))
        cv2.rectangle(frame, (panel_x, y_pos), (panel_x + bar_len, y_pos + 16),
                      shot_colour, -1)
        short = shot_label.replace("_", " ")[:12]
        cv2.putText(frame, f"{short:<12} {prob*100:>5.1f}%",
                    (panel_x, y_pos + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    return frame


def main():
    print("Loading model and resources...")
    model, idx_to_label, norm_mean, norm_std, device = load_resources()
    print(f"  Model: {model.count_parameters():,} parameters")
    print(f"  Classes: {list(idx_to_label.values())}")
    print(f"  Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print("\nStarting live inference. Press Q to quit.\n")

    pose = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Rolling buffer of keypoint frames
    buffer = collections.deque(maxlen=SEQUENCE_LENGTH)

    # Smoothing: keep last N predictions
    pred_history = collections.deque(maxlen=SMOOTHING_WINDOW)

    # Current display state
    current_label      = "Warming up..."
    current_confidence = 0.0
    current_probs      = np.zeros(len(idx_to_label))

    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = pose.process(rgb)
        rgb.flags.writeable = True

        # Draw skeleton
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
            )

        # Extract keypoints and fill buffer
        kp = extract_keypoints(results)
        if kp is not None:
            buffer.append(kp)

        # When buffer is full, run inference
        if len(buffer) == SEQUENCE_LENGTH:
            sequence     = np.array(buffer)               # (30, 132)
            label, conf, probs = predict(
                model, sequence, norm_mean, norm_std, idx_to_label, device
            )
            pred_history.append((label, conf))

            # Smoothed prediction: most common label in history
            if len(pred_history) >= 2:
                from collections import Counter
                label_counts   = Counter(p[0] for p in pred_history)
                current_label  = label_counts.most_common(1)[0][0]
                current_confidence = np.mean(
                    [c for l, c in pred_history if l == current_label]
                )
            else:
                current_label      = label
                current_confidence = conf
            current_probs      = probs

        # FPS
        curr_time = time.time()
        fps       = 1.0 / max(curr_time - prev_time, 1e-9)
        prev_time = curr_time

        # Draw overlay
        draw_overlay(
            frame, current_label, current_confidence,
            current_probs, idx_to_label, fps, len(buffer)
        )

        cv2.imshow("Cricket AI — Live Shot Classifier", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()
    print("Live inference ended.")


if __name__ == "__main__":
    main()
```

Run it:

```bash
python -m phase3_model.live_inference
```

You will see:
- Your live camera feed with skeleton overlay
- The predicted shot label in large text at the top
- A probability bar chart on the right updating in real time
- A progress bar at the bottom showing how full the 30-frame buffer is
- FPS counter in the top right

---

## 13. Step 10 — Tuning and Improving Accuracy

If your test accuracy is below 80%, work through this checklist before re-training.

### Common causes and fixes

**Low accuracy (< 70%)**

The most common cause is data quality, not the model.

```
1. Go back to Phase 2 and re-run inspect_data.py
2. Check trajectory plots — are there flat lines? (static samples)
3. Check class counts — is any class below 50 samples?
4. Re-clean with tighter thresholds, collect more data, re-train
```

**Specific shots always wrong (e.g., cut_shot ↔ cover_drive)**

These shots look similar in keypoints. Add features that distinguish them:

```python
# In extract_keypoints(), also compute:
# 1. Angles between joints (elbow angle, hip rotation)
# 2. Relative velocities (frame-to-frame difference)

def compute_joint_angle(a, b, c):
    """Angle at joint b, given points a-b-c."""
    ba = a - b
    bc = c - b
    cos_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    return np.arccos(np.clip(cos_angle, -1, 1))
```

**Overfitting (train acc 95%+, val acc < 75%)**

```python
# Increase dropout
dropout = 0.5

# Add weight decay
weight_decay = 1e-3

# Reduce model size
hidden_size = 64

# Collect more data (most effective)
```

**Underfitting (both train and val acc < 80% even after 80 epochs)**

```python
# Increase model capacity
hidden_size = 256
num_layers  = 3

# Lower learning rate
learning_rate = 0.0005

# Train longer
epochs = 150
```

### Hyperparameter search (simple grid)

```python
# Quick experiment — try these combinations and pick the best val_acc
experiments = [
    {"hidden_size": 64,  "dropout": 0.3, "lr": 0.001},
    {"hidden_size": 128, "dropout": 0.3, "lr": 0.001},   # ← default
    {"hidden_size": 128, "dropout": 0.4, "lr": 0.001},
    {"hidden_size": 256, "dropout": 0.3, "lr": 0.0005},
    {"hidden_size": 64,  "dropout": 0.2, "lr": 0.002},
]
```

Keep a note of which configuration gave the best validation accuracy. Do not look at test set performance until you have finalised your choice.

---

## 14. Understanding What the Model Learns

The LSTM does not learn rules like "if wrist moves up-right it's a cover drive." It learns abstract patterns in the 128-dimensional hidden state. You can peek at what it has learned using a technique called **gradient-based saliency** — which frames matter most to the prediction.

Add this optional analysis to `evaluate.py`:

```python
def compute_saliency(model, sequence_tensor, target_class):
    """
    Compute which frames the model paid most attention to.
    Higher gradient magnitude = more important for the prediction.
    """
    sequence_tensor.requires_grad_(True)
    logits = model(sequence_tensor)
    score  = logits[0, target_class]
    score.backward()

    # Gradient magnitude per frame
    saliency = sequence_tensor.grad.abs().mean(dim=-1).squeeze()  # (30,)
    return saliency.detach().numpy()
```

Plot the saliency curve and you will see the model typically pays most attention to frames 10–25 — the peak of the swing — and less to the setup (frames 1–5) and follow-through (frames 26–30).

---

## 15. Troubleshooting

### `ModuleNotFoundError: No module named 'phase3_model'`

You are not running from the `cricket-ai/` root directory. Always run scripts from the project root:

```bash
cd cricket-ai
python -m phase3_model.train
```

### Loss is NaN from epoch 1

Your dataset contains NaN or Inf values. Check:

```bash
python -c "
import numpy as np
X = np.load('data/splits/X_train.npy')
print('NaN:', np.any(np.isnan(X)))
print('Inf:', np.any(np.isinf(X)))
print('Min:', X.min(), 'Max:', X.max())
"
```

Go back to Phase 2 `clean_data.py` and re-run if NaN values are found.

### Training is very slow (> 30 min for 80 epochs)

- Confirm `model_complexity=1` (not 2) in MediaPipe settings in your Phase 2 recorder
- The slow step is the DataLoader, not the model — make sure you are loading pre-extracted `.npy` files, not raw videos
- On Windows, `num_workers` must be `0` — set it in CONFIG

### Val accuracy oscillates wildly (e.g., 60%, 80%, 55%, 82%)

This means batch size is too small relative to dataset size. Increase batch size:

```python
batch_size = 64
```

Or add learning rate warmup — start with a very small LR and gradually increase.

### Live inference always predicts the same class

- Your confidence threshold may be hiding the problem — lower it temporarily to `0.0` and watch raw predictions
- The model may have overfit — val accuracy is high but real-world performance differs because your Phase 2 recordings were too similar to each other
- Fix: record data with more variation — different clothing, different room, slightly different camera angle

### Live inference FPS is very low (< 5 fps)

The LSTM inference itself is fast. The bottleneck is MediaPipe. Switch to Lite mode:

```python
# In live_inference.py
pose = mp_pose.Pose(model_complexity=0, ...)  # 0 = Lite
```

---

## 16. Phase 3 Checklist

Complete all items before moving to Phase 4.

- [ ] PyTorch installed and verified (`torch.__version__` prints correctly)
- [ ] `dataset.py` runs and prints correct batch shapes `(B, 30, 132)`
- [ ] `model.py` runs — parameters count printed, forward pass shape correct
- [ ] Training started and completed without NaN loss
- [ ] `models/shot_classifier.pt` saved
- [ ] `models/norm_mean.npy` and `models/norm_std.npy` saved
- [ ] `models/training_history.json` saved
- [ ] Test set accuracy ≥ 75% (target: 85%+)
- [ ] Training curves plotted — val loss lower than train loss at best epoch
- [ ] Confusion matrix plotted — diagonal clearly dominant
- [ ] `classification_report.txt` saved to `outputs/`
- [ ] `export_model.py` runs — all required files shown as ✅
- [ ] `live_inference.py` runs — shot label appears on screen within 1–2 seconds of swing
- [ ] Confidence threshold tested — "..." shown when standing still
- [ ] `requirements.txt` updated

---

## 17. What Comes Next — Phase 4 Preview

In Phase 4 you will build the **AI bowler and scoring engine** — the game logic layer that sits on top of the shot classifier.

The AI bowler will:
1. Decide a delivery before each ball (line, length, pace, spin type)
2. Set a field based on your recent shot history
3. Receive the shot classification from your Phase 3 model
4. Cross-reference shot + delivery + field to compute runs or wicket
5. Maintain game state (score, wickets, overs, ball-by-ball log)

The scoring engine is pure Python logic — no ML required. By the end of Phase 4 you will have a **fully playable terminal-based cricket game** where the AI bowls at you and the real camera reads your shots.

---

*Cricket AI Project — Phase 3 Guide*  
*Built as part of a real-time cricket batting analysis system*

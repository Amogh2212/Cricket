"""Training loop for the LSTM model."""
import os
import time
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from phase3_model.dataset import build_dataloaders, compute_class_weights
from phase3_model.model import CricketShotLSTM

CONFIG = {
    "splits_dir":      "data/splits",
    "label_map_path":  "data/label_map.json",
    "model_save_path": "models/shot_classifier.pt",
    "config_save_path":"models/shot_classifier_config.json",
    "history_path":    "models/training_history.json",
    "input_size":   132,
    "hidden_size":  128,
    "num_layers":   2,
    "num_classes":  10, # Note: we have 10 classes
    "dropout":      0.55,
    "epochs":       80,
    "batch_size":   32,
    "learning_rate":0.0007,
    "weight_decay": 1e-3,
    "patience":     12,
    "min_delta":    0.001,
    "num_workers":  0,
    "normalise":    True,
    "pose_normalise": True,
    "add_velocity": True,
    "clean_data": True,
    "cleaning": {
        "min_motion": 0.002,
        "max_motion": 0.08,
        "min_visibility": 0.60,
    },
    "balanced_sampling": False,
    "class_weighting": True,
    "seed":         42,
}

def require_file(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required file not found: {path}")

def set_seed(seed: int):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_one_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimiser: optim.Optimizer, device: torch.device) -> tuple:
    model.train()
    total_loss, correct, total_samples = 0.0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimiser.zero_grad()
        
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimiser.step()

        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total_samples += len(y_batch)

    return total_loss / total_samples, correct / total_samples

@torch.no_grad()
def validate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple:
    model.eval()
    total_loss, correct, total_samples = 0.0, 0, 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item() * len(y_batch)
        correct += (logits.argmax(dim=1) == y_batch).sum().item()
        total_samples += len(y_batch)

    return total_loss / total_samples, correct / total_samples

class EarlyStopping:
    def __init__(self, patience: int, min_delta: float, save_path: str):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.save_path)
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


class AccuracyCheckpoint:
    def __init__(self, patience: int, min_delta: float, save_path: str):
        self.patience = patience
        self.min_delta = min_delta
        self.save_path = save_path
        self.best_acc = 0.0
        self.best_loss = float("inf")
        self.counter = 0
        self.best_epoch = 0

    def step(self, val_acc: float, val_loss: float, model: nn.Module, epoch: int) -> bool:
        if val_acc > self.best_acc + self.min_delta:
            self.best_acc = val_acc
            self.best_loss = val_loss
            self.counter = 0
            self.best_epoch = epoch
            torch.save(model.state_dict(), self.save_path)
            return False
        self.counter += 1
        return self.counter >= self.patience

def main():
    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    require_file(CONFIG["label_map_path"])
    splits_dir = Path(CONFIG["splits_dir"])
    for name in ["X_train.npy", "y_train.npy", "X_val.npy", "y_val.npy", "X_test.npy", "y_test.npy"]:
        require_file(str(splits_dir / name))

    with open(CONFIG["label_map_path"]) as f:
        label_map = json.load(f)
    CONFIG["num_classes"] = len(label_map)
    print(f"Shot classes ({CONFIG['num_classes']}): {list(label_map.keys())}")

    train_loader, val_loader, _, train_dataset = build_dataloaders(
        splits_dir=CONFIG["splits_dir"], batch_size=CONFIG["batch_size"], 
        normalise=CONFIG["normalise"], num_workers=CONFIG["num_workers"],
        pose_normalise=CONFIG["pose_normalise"], add_velocity=CONFIG["add_velocity"],
        balanced_sampling=CONFIG["balanced_sampling"],
        clean_data=CONFIG["clean_data"], cleaning_config=CONFIG["cleaning"],
    )
    CONFIG["input_size"] = train_dataset.feature_dim

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    if CONFIG["normalise"]:
        mean, std = train_dataset.get_stats()
        np.save("models/norm_mean.npy", mean)
        np.save("models/norm_std.npy",  std)
        print("Normalisation stats saved to models/")

    model = CricketShotLSTM(
        input_size=CONFIG["input_size"], hidden_size=CONFIG["hidden_size"],
        num_layers=CONFIG["num_layers"], num_classes=CONFIG["num_classes"],
        dropout=CONFIG["dropout"]
    ).to(device)
    model.save_config(
        CONFIG["config_save_path"],
        extra={
            "normalise": CONFIG["normalise"],
            "pose_normalise": CONFIG["pose_normalise"],
            "add_velocity": CONFIG["add_velocity"],
            "clean_data": CONFIG["clean_data"],
            "cleaning": CONFIG["cleaning"],
            "sequence_length": 30,
        },
    )

    class_weights = None
    if CONFIG["class_weighting"]:
        class_weights = compute_class_weights(train_dataset.y, CONFIG["num_classes"]).to(device)
        print(f"Class weights: {[round(v, 3) for v in class_weights.cpu().tolist()]}")

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimiser = optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimiser, mode="min", factor=0.5, patience=7)
    checkpoint = AccuracyCheckpoint(
        patience=CONFIG["patience"],
        min_delta=CONFIG["min_delta"],
        save_path=CONFIG["model_save_path"],
    )

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    start_time = time.time()

    for epoch in range(1, CONFIG["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimiser, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        current_lr = optimiser.param_groups[0]["lr"]

        for k, v in zip(["train_loss", "train_acc", "val_loss", "val_acc", "lr"], [train_loss, train_acc, val_loss, val_acc, current_lr]):
            history[k].append(v)

        should_stop = checkpoint.step(val_acc, val_loss, model, epoch)
        status = "best" if checkpoint.counter == 0 else f"patience {checkpoint.counter}/{CONFIG['patience']}"
        print(
            f"Epoch {epoch:02d} | T-Loss: {train_loss:.4f} T-Acc: {train_acc:.4f} | "
            f"V-Loss: {val_loss:.4f} V-Acc: {val_acc:.4f} | LR: {current_lr:.6f} | {status}"
        )

        if should_stop:
            print(f"Early stopping at epoch {epoch}")
            break

    print(f"Training complete in {time.time() - start_time:.1f}s")
    print(
        f"Best val acc: {checkpoint.best_acc:.4f} "
        f"(loss {checkpoint.best_loss:.4f}) at epoch {checkpoint.best_epoch}"
    )
    
    with open(CONFIG["history_path"], "w") as f:
        json.dump(history, f, indent=2)

if __name__ == "__main__":
    main()

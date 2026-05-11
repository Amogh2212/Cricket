"""PyTorch Dataset for cricket shot keypoint sequences.

Each item is:
  X: FloatTensor of shape (30, 132)
  y: LongTensor scalar -> integer class label
"""
import os
from collections import Counter
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

EXPECTED_SEQUENCE_SHAPE = (30, 132)
DEFAULT_CLEANING_CONFIG = {
    "enabled": True,
    "min_motion": 0.002,
    "max_motion": 0.08,
    "min_visibility": 0.60,
}


def compute_motion_score(sequence: np.ndarray) -> float:
    return float(np.mean(np.abs(np.diff(sequence, axis=0))))


def compute_avg_visibility(sequence: np.ndarray) -> float:
    return float(np.mean(sequence[:, 3::4]))


def audit_sequence(sequence: np.ndarray, cleaning_config: dict | None = None) -> tuple[bool, str]:
    config = {**DEFAULT_CLEANING_CONFIG, **(cleaning_config or {})}

    if sequence.shape != EXPECTED_SEQUENCE_SHAPE:
        return False, f"wrong_shape_{sequence.shape}"
    if not np.isfinite(sequence).all():
        return False, "nan_or_inf"

    motion = compute_motion_score(sequence)
    if motion < config["min_motion"]:
        return False, "static"
    if motion > config["max_motion"]:
        return False, "noisy"

    visibility = compute_avg_visibility(sequence)
    if visibility < config["min_visibility"]:
        return False, "low_visibility"

    return True, "ok"


def clean_split_arrays(
    X: np.ndarray,
    y: np.ndarray,
    split_name: str,
    cleaning_config: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, Counter, np.ndarray]:
    config = {**DEFAULT_CLEANING_CONFIG, **(cleaning_config or {})}
    if not config["enabled"]:
        return X, y, Counter(), np.arange(len(X))

    keep_mask = []
    rejected = Counter()
    for sequence in X:
        valid, reason = audit_sequence(sequence, config)
        keep_mask.append(valid)
        if not valid:
            rejected[reason] += 1

    keep_mask = np.asarray(keep_mask, dtype=bool)
    if not keep_mask.any():
        raise ValueError(f"Cleaning removed every sample from the {split_name} split.")

    removed = int((~keep_mask).sum())
    if removed:
        reasons = ", ".join(f"{reason}={count}" for reason, count in rejected.most_common())
        print(f"Cleaned {split_name}: removed {removed}/{len(X)} samples ({reasons})")
    else:
        print(f"Cleaned {split_name}: no samples removed")

    kept_indices = np.flatnonzero(keep_mask)
    return X[keep_mask], y[keep_mask], rejected, kept_indices


def normalise_pose_sequence(sequence: np.ndarray) -> np.ndarray:
    """Center pose around hips and scale by torso/shoulder size."""
    seq = sequence.reshape(sequence.shape[0], 33, 4).copy()
    coords = seq[:, :, :3]

    left_hip = coords[:, 23:24, :]
    right_hip = coords[:, 24:25, :]
    center = (left_hip + right_hip) / 2.0

    shoulder_width = np.linalg.norm(coords[:, 11, :2] - coords[:, 12, :2], axis=1)
    hip_width = np.linalg.norm(coords[:, 23, :2] - coords[:, 24, :2], axis=1)
    torso_height = np.linalg.norm(
        ((coords[:, 11, :2] + coords[:, 12, :2]) / 2.0)
        - ((coords[:, 23, :2] + coords[:, 24, :2]) / 2.0),
        axis=1,
    )
    scale = np.maximum.reduce([shoulder_width, hip_width, torso_height, np.full_like(shoulder_width, 1e-6)])

    coords = (coords - center) / scale[:, None, None]
    seq[:, :, :3] = coords
    return seq.reshape(sequence.shape).astype(np.float32)


def add_velocity_features(sequence: np.ndarray) -> np.ndarray:
    velocity = np.zeros_like(sequence, dtype=np.float32)
    velocity[1:] = sequence[1:] - sequence[:-1]
    return np.concatenate([sequence, velocity], axis=-1).astype(np.float32)


def preprocess_sequences(X: np.ndarray, pose_normalise: bool = True, add_velocity: bool = True) -> np.ndarray:
    processed = X.astype(np.float32, copy=True)
    if pose_normalise:
        processed = np.stack([normalise_pose_sequence(seq) for seq in processed]).astype(np.float32)
    if add_velocity:
        processed = np.stack([add_velocity_features(seq) for seq in processed]).astype(np.float32)
    return processed

class CricketShotDataset(Dataset):
    def __init__(
        self,
        X_path: str,
        y_path: str,
        normalise: bool = True,
        stats: tuple = None,
        pose_normalise: bool = True,
        add_velocity: bool = True,
        clean_data: bool = True,
        cleaning_config: dict | None = None,
        split_name: str = "dataset",
    ):
        self.X_raw = np.load(X_path).astype(np.float32)  # (N, 30, 132)
        self.y     = np.load(y_path).astype(np.int64)    # (N,)

        assert len(self.X_raw) == len(self.y), f"X and y length mismatch: {len(self.X_raw)} vs {len(self.y)}"

        config = {**DEFAULT_CLEANING_CONFIG, **(cleaning_config or {}), "enabled": clean_data}
        self.X_raw, self.y, self.rejected, self.kept_indices = clean_split_arrays(
            self.X_raw,
            self.y,
            split_name=split_name,
            cleaning_config=config,
        )

        self.normalise = normalise
        self.pose_normalise = pose_normalise
        self.add_velocity = add_velocity
        self.X_features = preprocess_sequences(
            self.X_raw,
            pose_normalise=pose_normalise,
            add_velocity=add_velocity,
        )
        self.feature_dim = self.X_features.shape[-1]

        if normalise:
            if stats is None:
                # Compute stats from this split (use only for training set)
                self.mean = self.X_features.mean(axis=(0, 1), keepdims=True)
                self.std  = self.X_features.std(axis=(0, 1),  keepdims=True)
                self.std  = np.where(self.std == 0, 1.0, self.std)       # avoid div/0
            else:
                self.mean, self.std = stats

            self.X = (self.X_features - self.mean) / self.std
        else:
            self.X = self.X_features

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple:
        x = torch.from_numpy(self.X[idx])    # (30, 132)
        y = torch.tensor(self.y[idx])        # scalar
        return x, y

    def get_stats(self) -> tuple:
        """Return (mean, std) for use with val/test datasets."""
        return self.mean, self.std


def compute_class_weights(labels: np.ndarray, num_classes: int) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    splits_dir: str,
    batch_size: int = 32,
    normalise: bool = True,
    num_workers: int = 0,
    pose_normalise: bool = True,
    add_velocity: bool = True,
    balanced_sampling: bool = True,
    clean_data: bool = True,
    cleaning_config: dict | None = None,
) -> tuple:
    X_train_path = os.path.join(splits_dir, "X_train.npy")
    y_train_path = os.path.join(splits_dir, "y_train.npy")
    X_val_path   = os.path.join(splits_dir, "X_val.npy")
    y_val_path   = os.path.join(splits_dir, "y_val.npy")
    X_test_path  = os.path.join(splits_dir, "X_test.npy")
    y_test_path  = os.path.join(splits_dir, "y_test.npy")

    train_dataset = CricketShotDataset(
        X_train_path,
        y_train_path,
        normalise=normalise,
        pose_normalise=pose_normalise,
        add_velocity=add_velocity,
        clean_data=clean_data,
        cleaning_config=cleaning_config,
        split_name="train",
    )
    stats = train_dataset.get_stats() if normalise else None
    
    val_dataset  = CricketShotDataset(
        X_val_path,
        y_val_path,
        normalise=normalise,
        stats=stats,
        pose_normalise=pose_normalise,
        add_velocity=add_velocity,
        clean_data=clean_data,
        cleaning_config=cleaning_config,
        split_name="val",
    )
    test_dataset = CricketShotDataset(
        X_test_path,
        y_test_path,
        normalise=normalise,
        stats=stats,
        pose_normalise=pose_normalise,
        add_velocity=add_velocity,
        clean_data=clean_data,
        cleaning_config=cleaning_config,
        split_name="test",
    )

    sampler = None
    shuffle = True
    if balanced_sampling:
        num_classes = int(train_dataset.y.max()) + 1
        class_weights = compute_class_weights(train_dataset.y, num_classes).numpy()
        sample_weights = class_weights[train_dataset.y]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"DataLoaders built:")
    print(f"  Train: {len(train_dataset)} samples | {len(train_loader)} batches")
    print(f"  Val:   {len(val_dataset)} samples | {len(val_loader)} batches")
    print(f"  Test:  {len(test_dataset)} samples | {len(test_loader)} batches")

    return train_loader, val_loader, test_loader, train_dataset

if __name__ == "__main__":
    loaders = build_dataloaders("data/splits", batch_size=16)
    X_batch, y_batch = next(iter(loaders[0]))
    print(f"  X shape: {X_batch.shape}")
    print(f"  y shape: {y_batch.shape}")

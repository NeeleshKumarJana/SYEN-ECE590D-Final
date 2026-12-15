import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets" / "onhw_indep_fold0"
CONFIG = ROOT / "configs"

SEED = 42
VAL_FRACTION = 0.10

rng = np.random.default_rng(SEED)

X = np.load(DATA / "X_train.npy", allow_pickle=True)
y = np.load(DATA / "y_train.npy")

# Remove empty recordings
valid = np.array([
    i for i, sample in enumerate(X)
    if len(sample) > 0
], dtype=np.int64)

# Stratified split by character
train_parts = []
val_parts = []

for label in np.unique(y[valid]):
    indices = valid[y[valid] == label].copy()
    rng.shuffle(indices)

    n_val = max(1, round(len(indices) * VAL_FRACTION))

    val_parts.append(indices[:n_val])
    train_parts.append(indices[n_val:])

train_idx = np.concatenate(train_parts)
val_idx = np.concatenate(val_parts)

rng.shuffle(train_idx)
rng.shuffle(val_idx)

assert len(np.intersect1d(train_idx, val_idx)) == 0
assert len(train_idx) + len(val_idx) == len(valid)

# Compute sensor statistics using training subset ONLY
sums = np.zeros(13, dtype=np.float64)
squares = np.zeros(13, dtype=np.float64)
count = 0

for i in train_idx:
    arr = np.asarray(X[i], dtype=np.float64)

    assert arr.ndim == 2 and arr.shape[1] == 13

    sums += arr.sum(axis=0)
    squares += np.square(arr).sum(axis=0)
    count += len(arr)

mean = sums / count
std = np.sqrt(np.maximum(squares / count - mean**2, 0))
std = np.maximum(std, 1e-6)

split_dir = CONFIG / "splits"
split_dir.mkdir(parents=True, exist_ok=True)

split_file = split_dir / "onhw_fold0.npz"

np.savez_compressed(
    split_file,
    train_indices=train_idx,
    val_indices=val_idx
)

config = {
    "dataset": "OnHW-chars",
    "official_fold": "onhw2_both_indep_0",
    "seed": SEED,
    "channels": 13,
    "max_length": 256,
    "labels": sorted(np.unique(y).tolist()),
    "mean": mean.tolist(),
    "std": std.tolist(),
    "train_samples": len(train_idx),
    "validation_samples": len(val_idx),
    "split_file": "configs/splits/onhw_fold0.npz"
}

config_file = CONFIG / "onhw_fold0_trainval.json"
config_file.write_text(json.dumps(config, indent=2))

print("\n========== SPLIT RESULTS ==========")
print("Training samples:", len(train_idx))
print("Validation samples:", len(val_idx))
print("Official test samples:", 7956)
print("Training classes:", len(np.unique(y[train_idx])))
print("Validation classes:", len(np.unique(y[val_idx])))
print("Train/validation overlap:", len(
    np.intersect1d(train_idx, val_idx)
))
print("Sensor channels:", len(mean))
print("Random seed:", SEED)
print("Split saved:", split_file)
print("Config saved:", config_file)
print("\nTraining/validation preparation successful!")

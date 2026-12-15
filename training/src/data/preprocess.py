import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "datasets" / "onhw_indep_fold0"
CONFIG = ROOT / "configs" / "onhw_fold0.json"

MAX_LEN = 256
CHANNELS = 13

def fit_statistics():
    X = np.load(DATA / "X_train.npy", allow_pickle=True)
    y = np.load(DATA / "y_train.npy", allow_pickle=True)

    sums = np.zeros(CHANNELS, dtype=np.float64)
    squares = np.zeros(CHANNELS, dtype=np.float64)
    count = 0
    valid = 0

    for sample in X:
        arr = np.asarray(sample, dtype=np.float64)
        if len(arr) == 0:
            continue

        sums += arr.sum(axis=0)
        squares += np.square(arr).sum(axis=0)
        count += len(arr)
        valid += 1

    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean**2, 0))
    std = np.maximum(std, 1e-6)

    config = {
        "dataset": "OnHW-chars",
        "split": "both_indep_0",
        "channels": CHANNELS,
        "max_length": MAX_LEN,
        "mean": mean.tolist(),
        "std": std.tolist(),
        "labels": sorted(np.unique(y).tolist()),
        "valid_train_samples": valid,
    }

    CONFIG.parent.mkdir(parents=True, exist_ok=True)
    CONFIG.write_text(json.dumps(config, indent=2))

    return config

def transform(sample, config):
    arr = np.asarray(sample, dtype=np.float32)

    if arr.ndim != 2 or arr.shape[1] != CHANNELS:
        raise ValueError(f"Unexpected shape: {arr.shape}")
    if len(arr) == 0:
        raise ValueError("Empty sequence")

    if len(arr) > MAX_LEN:
        old_t = np.linspace(0, 1, len(arr))
        new_t = np.linspace(0, 1, MAX_LEN)
        arr = np.stack([
            np.interp(new_t, old_t, arr[:, c])
            for c in range(CHANNELS)
        ], axis=1).astype(np.float32)

    mean = np.asarray(config["mean"], dtype=np.float32)
    std = np.asarray(config["std"], dtype=np.float32)

    arr = (arr - mean) / std

    length = len(arr)
    output = np.zeros((MAX_LEN, CHANNELS), dtype=np.float32)
    mask = np.zeros(MAX_LEN, dtype=bool)

    output[:length] = arr
    mask[:length] = True

    return output, mask

if __name__ == "__main__":
    config = fit_statistics()
    X = np.load(DATA / "X_train.npy", allow_pickle=True)

    sample = next(s for s in X if len(s) > 0)
    output, mask = transform(sample, config)

    print("Training samples:", len(X))
    print("Valid training samples:", config["valid_train_samples"])
    print("Classes:", len(config["labels"]))
    print("Output shape:", output.shape)
    print("Valid time steps:", int(mask.sum()))
    print("Padded time steps:", int((~mask).sum()))
    print("All values finite:", bool(np.isfinite(output).all()))
    print("Statistics saved:", CONFIG)

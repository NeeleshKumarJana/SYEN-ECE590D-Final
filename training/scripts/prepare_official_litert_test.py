import json
from pathlib import Path

import numpy as np

from scripts.train_teacher import make_dataset

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "datasets/onhw_indep_fold0"

OUTPUT = (
    ROOT / "results/official_writer_independent_test"
    / "litert_test_inputs.npz"
)

CHANNELS = [0, 1, 2, 6, 7, 8]

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

print("\n========== PREPARING OFFICIAL LITERT TEST ==========")

X_test = np.load(DATA / "X_test.npy", allow_pickle=True)
y_test = np.load(DATA / "y_test.npy", allow_pickle=True)

indices = np.arange(len(X_test))

dataset = make_dataset(
    X_test,
    y_test,
    indices,
    config
)

x13, valid_mask, targets = dataset.tensors

# Select the exact six student IMU channels.
x6 = x13[:, :, CHANNELS].numpy()

# Model's TFLite input layout is (N, 6, 256).
imu = np.transpose(x6, (0, 2, 1)).copy()

# Match the existing official ONNX evaluator.
lengths = valid_mask.sum(dim=1).numpy()
pool_lengths = (lengths + 15) // 16

pool_mask = (
    np.arange(16)[None, :] < pool_lengths[:, None]
).astype(np.float32)

labels = targets.numpy().astype(np.int64)

assert imu.shape == (len(labels), 6, 256)
assert pool_mask.shape == (len(labels), 16)
assert np.isfinite(imu).all()
assert np.isfinite(pool_mask).all()
assert labels.min() >= 0
assert labels.max() < 52

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    OUTPUT,
    imu=imu,
    pool_mask=pool_mask,
    labels=labels
)

print("\n========== EXPORTED DATA ==========")
print("Recordings:", len(labels))
print("IMU shape:", imu.shape)
print("Pooling mask shape:", pool_mask.shape)
print("Labels shape:", labels.shape)
print("Unique classes:", len(np.unique(labels)))
print("Saved:", OUTPUT)
print("File size (MB):", round(OUTPUT.stat().st_size / 1e6, 2))

print("\nSTEP 65A COMPLETE!")

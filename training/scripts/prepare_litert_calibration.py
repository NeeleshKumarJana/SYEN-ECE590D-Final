import json
from pathlib import Path

import numpy as np

from src.data.preprocess import transform

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/student_6ch_litert/calibration"
OUT.mkdir(parents=True, exist_ok=True)

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

with np.load(ROOT / config["split_file"]) as splits:
    train_idx = splits["train_indices"]
    val_idx = splits["val_indices"]

X = np.load(
    ROOT / "datasets/onhw_indep_fold0/X_train.npy",
    allow_pickle=True
)
y = np.load(
    ROOT / "datasets/onhw_indep_fold0/y_train.npy"
)

CHANNELS = [0, 1, 2, 6, 7, 8]

rng = np.random.default_rng(42)
selected = []

for label in config["labels"]:
    candidates = train_idx[y[train_idx] == label]
    selected.extend(
        rng.choice(candidates, 12, replace=False).tolist()
    )

selected = np.array(selected, dtype=np.int64)
rng.shuffle(selected)

assert len(selected) == 624
assert np.intersect1d(selected, val_idx).size == 0

imu_batches = []
pool_batches = []

for index in selected:
    signal, valid = transform(X[int(index)], config)

    imu = signal[:, CHANNELS].T
    length = int(valid.sum())
    pool_length = (length + 15) // 16

    pool = (
        np.arange(16) < pool_length
    ).astype(np.float32)

    imu_batches.append(imu)
    pool_batches.append(pool)

imu_data = np.stack(imu_batches).astype(np.float32)
pool_data = np.stack(pool_batches).astype(np.float32)

assert imu_data.shape == (624, 6, 256)
assert pool_data.shape == (624, 16)
assert np.isfinite(imu_data).all()

np.save(OUT / "imu_calibration.npy", imu_data)
np.save(OUT / "pool_calibration.npy", pool_data)

print("\n========== LITERT CALIBRATION DATA ==========")
print("Recordings:", len(selected))
print("IMU shape:", imu_data.shape)
print("Pooling mask shape:", pool_data.shape)
print("IMU minimum:", float(imu_data.min()))
print("IMU maximum:", float(imu_data.max()))
print("IMU mean:", float(imu_data.mean()))
print("IMU standard deviation:", float(imu_data.std()))
print("Pool values:", np.unique(pool_data))
print("\nFiles saved in:", OUT)
print("Calibration data preparation complete!")

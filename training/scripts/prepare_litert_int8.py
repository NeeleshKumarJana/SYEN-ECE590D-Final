import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
folder = root / "results/student_6ch_litert/calibration"

imu = np.load(folder / "imu_calibration.npy")
pool = np.load(folder / "pool_calibration.npy")

assert imu.shape == (624, 6, 256)
assert pool.shape == (624, 16)

minimum = float(imu.min())
maximum = float(imu.max())
span = maximum - minimum

assert span > 0

# Temporary 0-1 calibration representation.
unit_imu = ((imu - minimum) / span).astype(np.float32)

# onnx2tf recovers the real signal using:
# recovered = (unit_imu - mean) / std
mean = -minimum / span
std = 1.0 / span

recovered = (unit_imu - mean) / std
difference = float(np.max(np.abs(recovered - imu)))

assert np.allclose(recovered, imu, atol=1e-4, rtol=1e-5)
assert unit_imu.min() >= -1e-6
assert unit_imu.max() <= 1.000001

np.save(folder / "imu_unit.npy", unit_imu)
np.save(folder / "pool_unit.npy", pool.astype(np.float32))

settings = {
    "imu_mean": json.dumps([mean]),
    "imu_std": json.dumps([std]),
    "original_min": minimum,
    "original_max": maximum,
    "reconstruction_error": difference
}

(folder / "unit_settings.json").write_text(
    json.dumps(settings, indent=2)
)

print("\n========== CALIBRATION PREPARED ==========")
print("IMU shape:", unit_imu.shape)
print("IMU range:", float(unit_imu.min()), float(unit_imu.max()))
print("Pool shape:", pool.shape)
print("Maximum reconstruction error:", difference)
print("Calibration preparation successful!")

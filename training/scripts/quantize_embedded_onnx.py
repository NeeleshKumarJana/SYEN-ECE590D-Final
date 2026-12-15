import json
from pathlib import Path
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

from src.data.preprocess import transform

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/onhw_indep_fold0"
OUT = ROOT / "results/student_6ch_onnx"
OUT.mkdir(parents=True, exist_ok=True)

SOURCE = OUT / "student_embedded_fp32.onnx"
TARGET = OUT / "student_embedded_int8_qdq.onnx"

CHANNELS = [0, 1, 2, 6, 7, 8]

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

with np.load(ROOT / config["split_file"]) as split:
    train_idx = split["train_indices"]
    val_idx = split["val_indices"]

assert np.intersect1d(train_idx, val_idx).size == 0

X = np.load(DATA / "X_train.npy", allow_pickle=True)
y = np.load(DATA / "y_train.npy")


def prepare_one(index):
    signal, valid = transform(X[int(index)], config)

    length = int(valid.sum())
    pool_length = (length + 15) // 16

    # Select 6 channels first, then add batch dimension.
    imu = signal[:, CHANNELS][None, :, :].astype(np.float32)

    pool_mask = (
        np.arange(16) < pool_length
    )[None, :].astype(np.float32)

    assert imu.shape == (1, 256, 6), imu.shape
    assert pool_mask.shape == (1, 16), pool_mask.shape

    return {
        "imu": imu,
        "pool_mask": pool_mask,
    }


# Select 12 training recordings per character.
rng = np.random.default_rng(42)
selected = []

for label in config["labels"]:
    candidates = train_idx[y[train_idx] == label]
    chosen = rng.choice(candidates, 12, replace=False)
    selected.extend(chosen.tolist())

selected = np.array(selected, dtype=np.int64)
rng.shuffle(selected)


class EmbeddedCalibrationReader(CalibrationDataReader):
    def __init__(self, indices):
        self.indices = indices
        self.rewind()

    def get_next(self):
        if self.position >= len(self.indices):
            return None

        index = self.indices[self.position]
        self.position += 1

        return prepare_one(index)

    def rewind(self):
        self.position = 0


print("\n========== INPUT VERIFICATION ==========", flush=True)

sample = prepare_one(selected[0])

print("IMU shape:", sample["imu"].shape)
print("Pooling mask shape:", sample["pool_mask"].shape)
print("Calibration recordings:", len(selected))

assert SOURCE.exists(), f"Missing model: {SOURCE}"

print("\nStarting INT8 quantization...", flush=True)

quantize_static(
    model_input=str(SOURCE),
    model_output=str(TARGET),
    calibration_data_reader=EmbeddedCalibrationReader(selected),
    quant_format=QuantFormat.QDQ,
    activation_type=QuantType.QInt8,
    weight_type=QuantType.QInt8,
    per_channel=True,
    calibrate_method=CalibrationMethod.MinMax,
    op_types_to_quantize=["Conv", "Gemm"],
)

graph = onnx.load(str(TARGET))
onnx.checker.check_model(graph)

ops = Counter(node.op_type for node in graph.graph.node)

print("\n========== QUANTIZED GRAPH ==========")
print("Total nodes:", len(graph.graph.node))
print("QuantizeLinear:", ops["QuantizeLinear"])
print("DequantizeLinear:", ops["DequantizeLinear"])

fp_session = ort.InferenceSession(
    str(SOURCE),
    providers=["CPUExecutionProvider"]
)

int8_session = ort.InferenceSession(
    str(TARGET),
    providers=["CPUExecutionProvider"]
)

label_map = {
    str(label): i
    for i, label in enumerate(config["labels"])
}

fp_correct = 0
int8_correct = 0
agreement = 0

print("\nEvaluating validation recordings...", flush=True)

for index in val_idx:
    inputs = prepare_one(index)

    fp = fp_session.run(None, inputs)[0]
    q = int8_session.run(None, inputs)[0]

    fp_pred = int(fp.argmax())
    q_pred = int(q.argmax())
    actual = label_map[str(y[int(index)])]

    fp_correct += int(fp_pred == actual)
    int8_correct += int(q_pred == actual)
    agreement += int(fp_pred == q_pred)

total = len(val_idx)

fp_acc = 100 * fp_correct / total
int8_acc = 100 * int8_correct / total

fp_bytes = SOURCE.stat().st_size
int8_bytes = TARGET.stat().st_size

print("\n========== FULL VALIDATION ==========")
print("Recordings:", total)
print(f"FP32 accuracy: {fp_acc:.2f}%")
print(f"INT8 accuracy: {int8_acc:.2f}%")
print(f"Accuracy change: {int8_acc - fp_acc:+.2f} pp")
print(f"Prediction agreement: {100 * agreement / total:.2f}%")

print("\n========== MODEL STORAGE ==========")
print("FP32 bytes:", fp_bytes)
print("INT8 bytes:", int8_bytes)
print(f"Reduction factor: {fp_bytes / int8_bytes:.2f}x")

results = {
    "model": "fixed_shape_embedded_student",
    "method": "static_int8_qdq",
    "calibration_samples": len(selected),
    "validation_samples": total,
    "fp32_accuracy": fp_acc,
    "int8_accuracy": int8_acc,
    "accuracy_change_pp": int8_acc - fp_acc,
    "fp32_bytes": fp_bytes,
    "int8_bytes": int8_bytes,
    "quantize_nodes": ops["QuantizeLinear"],
    "dequantize_nodes": ops["DequantizeLinear"],
    "integer_only_model": False,
}

(OUT / "embedded_int8_results.json").write_text(
    json.dumps(results, indent=2)
)

print("\nEmbedded INT8 quantization complete!")

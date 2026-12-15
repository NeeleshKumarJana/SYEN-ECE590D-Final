import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "results/official_writer_independent_test"
    / "litert_test_inputs.npz"
)

FP32_PATH = (
    ROOT / "results/student_6ch_litert"
    / "student_embedded_fp32_float32.tflite"
)

INT8_PATH = (
    ROOT / "results/student_6ch_litert_int8_attempt"
    / "student_embedded_fp32_full_integer_quant.tflite"
)

OUTPUT_PATH = (
    ROOT / "results/official_writer_independent_test"
    / "litert_full_int8_results.json"
)


def load_model(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    interpreter = Interpreter(
        model_path=str(path),
        num_threads=2
    )
    interpreter.allocate_tensors()

    inputs = interpreter.get_input_details()
    outputs = interpreter.get_output_details()

    if len(inputs) != 2 or len(outputs) != 1:
        raise RuntimeError(
            f"Unexpected model I/O structure: {path.name}"
        )

    input_map = {}

    for detail in inputs:
        shape = tuple(int(x) for x in detail["shape"])

        if shape == (1, 6, 256):
            input_map["imu"] = detail
        elif shape == (1, 16):
            input_map["pool_mask"] = detail
        else:
            raise RuntimeError(
                f"Unexpected input shape: {shape}"
            )

    if set(input_map) != {"imu", "pool_mask"}:
        raise RuntimeError("Missing expected model inputs")

    output = outputs[0]

    if tuple(int(x) for x in output["shape"]) != (1, 52):
        raise RuntimeError("Unexpected output shape")

    return interpreter, input_map, output


def convert_input(values, detail):
    dtype = np.dtype(detail["dtype"])

    if dtype == np.dtype("float32"):
        return np.asarray(values, dtype=np.float32)

    if dtype == np.dtype("int8"):
        scale, zero_point = detail["quantization"]

        if scale <= 0:
            raise RuntimeError("Invalid INT8 input scale")

        quantized = np.rint(
            values.astype(np.float32) / scale + zero_point
        )

        return np.clip(
            quantized, -128, 127
        ).astype(np.int8)

    raise RuntimeError(f"Unsupported input dtype: {dtype}")


def predict(interpreter, inputs, output, imu, pool):
    interpreter.set_tensor(
        inputs["imu"]["index"],
        convert_input(imu, inputs["imu"])
    )

    interpreter.set_tensor(
        inputs["pool_mask"]["index"],
        convert_input(pool, inputs["pool_mask"])
    )

    interpreter.invoke()

    logits = interpreter.get_tensor(output["index"])

    return int(np.argmax(logits))


print("\n========== OFFICIAL WRITER-INDEPENDENT TEST ==========")

with np.load(DATA_PATH, allow_pickle=False) as data:
    imu = data["imu"].astype(np.float32)
    pool = data["pool_mask"].astype(np.float32)
    labels = data["labels"].astype(np.int64)

count = len(labels)

assert count == 7956, f"Unexpected test count: {count}"
assert imu.shape == (count, 6, 256)
assert pool.shape == (count, 16)
assert len(np.unique(labels)) == 52
assert np.isfinite(imu).all()
assert np.isfinite(pool).all()

print("Test recordings:", count)
print("Unique characters:", len(np.unique(labels)))

print("\n========== LOADING MODELS ==========")

fp_interpreter, fp_inputs, fp_output = load_model(FP32_PATH)
q_interpreter, q_inputs, q_output = load_model(INT8_PATH)

print("FP32 model:", FP32_PATH.name)
print("INT8 model:", INT8_PATH.name)
print("INT8 model bytes:", INT8_PATH.stat().st_size)

for name, detail in q_inputs.items():
    print(
        f"INT8 input {name}:",
        "dtype =", detail["dtype"],
        "quantization =", detail["quantization"]
    )

print(
    "INT8 output:",
    q_output["dtype"],
    q_output["quantization"]
)

if not all(
    np.dtype(d["dtype"]) == np.dtype("int8")
    for d in [*q_inputs.values(), q_output]
):
    raise RuntimeError(
        "Full INT8 model has non-INT8 external tensors"
    )

fp_correct = 0
q_correct = 0
agreement = 0
lost = 0
gained = 0

print("\n========== RUNNING INFERENCE ==========", flush=True)

for i in range(count):
    imu_sample = imu[i:i+1]
    pool_sample = pool[i:i+1]
    truth = int(labels[i])

    fp_pred = predict(
        fp_interpreter,
        fp_inputs,
        fp_output,
        imu_sample,
        pool_sample
    )

    q_pred = predict(
        q_interpreter,
        q_inputs,
        q_output,
        imu_sample,
        pool_sample
    )

    fp_ok = fp_pred == truth
    q_ok = q_pred == truth

    fp_correct += int(fp_ok)
    q_correct += int(q_ok)
    agreement += int(fp_pred == q_pred)

    lost += int(fp_ok and not q_ok)
    gained += int(q_ok and not fp_ok)

    if (i + 1) % 1000 == 0 or i + 1 == count:
        print(
            f"Evaluated {i+1}/{count}",
            flush=True
        )

fp_accuracy = 100.0 * fp_correct / count
q_accuracy = 100.0 * q_correct / count
agreement_pct = 100.0 * agreement / count
change = q_accuracy - fp_accuracy

print("\n========== FINAL OFFICIAL TEST RESULTS ==========")

print("Test recordings:", count)
print(f"FP32 TFLite accuracy:     {fp_accuracy:.4f}%")
print(f"Full INT8 TFLite accuracy: {q_accuracy:.4f}%")
print(f"Accuracy change:          {change:+.4f} pp")
print(f"Prediction agreement:     {agreement_pct:.4f}%")
print("FP32 correct -> INT8 wrong:", lost)
print("FP32 wrong -> INT8 correct:", gained)

results = {
    "dataset": "OnHW-chars",
    "split": "official_writer_independent_fold0_test",
    "samples": count,
    "classes": 52,
    "fp32_tflite_correct": fp_correct,
    "fp32_tflite_accuracy": fp_accuracy,
    "full_int8_tflite_correct": q_correct,
    "full_int8_tflite_accuracy": q_accuracy,
    "accuracy_change_pp": change,
    "prediction_agreement_pct": agreement_pct,
    "fp32_correct_int8_wrong": lost,
    "fp32_wrong_int8_correct": gained,
    "full_int8_model_bytes": INT8_PATH.stat().st_size,
    "execution": "Desktop LiteRT CPU interpreter"
}

OUTPUT_PATH.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\nSaved:", OUTPUT_PATH)
print("\nSTEP 65B COMPLETE!")

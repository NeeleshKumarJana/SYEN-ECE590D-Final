import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter

from src.data.preprocess import transform

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "results/student_6ch_litert_int8_attempt"
ONNX_DIR = ROOT / "results/student_6ch_onnx"
CHANNELS = [0, 1, 2, 6, 7, 8]

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

with np.load(ROOT / config["split_file"]) as splits:
    indices = splits["val_indices"][:128]

X = np.load(
    ROOT / "datasets/onhw_indep_fold0/X_train.npy",
    allow_pickle=True
)

y = np.load(
    ROOT / "datasets/onhw_indep_fold0/y_train.npy",
    allow_pickle=True
)

labels = {
    str(label): i
    for i, label in enumerate(config["labels"])
}

onnx_session = ort.InferenceSession(
    str(ONNX_DIR / "student_embedded_fp32.onnx"),
    providers=["CPUExecutionProvider"]
)


def prepare(index):
    signal, valid = transform(X[int(index)], config)

    length = int(valid.sum())
    pool_length = (length + 15) // 16

    return {
        "imu": signal[:, CHANNELS][None, :, :].astype(np.float32),
        "pool_mask": (
            np.arange(16) < pool_length
        )[None, :].astype(np.float32)
    }


def encode_input(value, detail):
    dtype = np.dtype(detail["dtype"])

    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail["quantization"]

        if scale <= 0:
            raise RuntimeError(
                f"Invalid input quantization scale: {detail['name']}"
            )

        limits = np.iinfo(dtype)

        quantized = np.round(value / scale + zero_point)
        quantized = np.clip(
            quantized, limits.min, limits.max
        )

        return quantized.astype(dtype)

    return value.astype(dtype)


def decode_output(value, detail):
    dtype = np.dtype(detail["dtype"])

    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail["quantization"]

        if scale <= 0:
            raise RuntimeError(
                f"Invalid output quantization scale: {detail['name']}"
            )

        return (
            value.astype(np.float32) - zero_point
        ) * scale

    return value.astype(np.float32)


def infer_tflite(interpreter, inputs):
    for detail in interpreter.get_input_details():
        shape = tuple(int(d) for d in detail["shape"])

        if shape == (1, 256, 6):
            value = inputs["imu"]

        elif shape == (1, 6, 256):
            value = inputs["imu"].transpose(0, 2, 1)

        elif shape == (1, 16):
            value = inputs["pool_mask"]

        else:
            raise RuntimeError(
                f"Unknown input: {detail['name']} {shape}"
            )

        encoded = encode_input(value, detail)
        interpreter.set_tensor(detail["index"], encoded)

    interpreter.invoke()

    detail = interpreter.get_output_details()[0]
    raw_output = interpreter.get_tensor(detail["index"])

    return decode_output(raw_output, detail)


# Prepare reference predictions once.
samples = []

for index in indices:
    inputs = prepare(index)
    logits = onnx_session.run(None, inputs)[0]

    samples.append((
        inputs,
        logits,
        labels[str(y[int(index)])]
    ))

reference_correct = sum(
    int(int(logits.argmax()) == actual)
    for _, logits, actual in samples
)

print("\n========== REFERENCE ==========")
print("Samples:", len(samples))
print(
    f"ONNX FP32 accuracy: "
    f"{100 * reference_correct / len(samples):.2f}%"
)

results = {}

models = [
    (
        "INT8",
        "student_embedded_fp32_integer_quant.tflite"
    ),
    (
        "FULL_INT8",
        "student_embedded_fp32_full_integer_quant.tflite"
    )
]

for model_name, filename in models:
    path = MODEL_DIR / filename

    print(f"\n========== {model_name} ==========")
    print("File size:", path.stat().st_size, "bytes")

    try:
        interpreter = Interpreter(
            model_path=str(path),
            num_threads=1
        )

        interpreter.allocate_tensors()

        for detail in interpreter.get_input_details():
            print(
                "Input:",
                detail["name"],
                tuple(detail["shape"]),
                detail["dtype"],
                "quantization:",
                detail["quantization"]
            )

        for detail in interpreter.get_output_details():
            print(
                "Output:",
                detail["name"],
                tuple(detail["shape"]),
                detail["dtype"],
                "quantization:",
                detail["quantization"]
            )

        correct = 0
        agreement = 0
        max_difference = 0.0

        for inputs, reference, actual in samples:
            output = infer_tflite(interpreter, inputs)

            if output.shape != (1, 52):
                raise RuntimeError(
                    f"Unexpected output shape: {output.shape}"
                )

            if not np.isfinite(output).all():
                raise RuntimeError("Non-finite model output")

            reference_pred = int(reference.argmax())
            prediction = int(output.argmax())

            correct += int(prediction == actual)
            agreement += int(prediction == reference_pred)

            difference = float(
                np.max(np.abs(reference - output))
            )

            max_difference = max(
                max_difference, difference
            )

        accuracy = 100 * correct / len(samples)
        agreement_pct = 100 * agreement / len(samples)

        print("\nRESULTS:")
        print(f"Accuracy: {accuracy:.2f}%")
        print(f"ONNX prediction agreement: {agreement_pct:.2f}%")
        print("Maximum logit difference:", max_difference)

        results[model_name] = {
            "status": "success",
            "model_bytes": path.stat().st_size,
            "samples": len(samples),
            "accuracy": accuracy,
            "onnx_agreement": agreement_pct,
            "maximum_logit_difference": max_difference
        }

    except Exception as error:
        print("MODEL ERROR:", type(error).__name__, str(error))

        results[model_name] = {
            "status": "failed",
            "error": str(error)
        }

output_path = MODEL_DIR / "int8_verification.json"

output_path.write_text(
    json.dumps(results, indent=2)
)

print("\n========== SUMMARY ==========")

for name, result in results.items():
    print(name, result)

print("\nSaved:", output_path)
print("INT8 verification complete!")

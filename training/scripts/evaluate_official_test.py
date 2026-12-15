import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_teacher import make_dataset
from src.models.teacher import IMUTransformerTeacher
from src.models.student import IMUStudent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/onhw_indep_fold0"
OUT = ROOT / "results/official_writer_independent_test"
OUT.mkdir(parents=True, exist_ok=True)

CHANNELS = [0, 1, 2, 6, 7, 8]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

print("\n========== OFFICIAL ONHW TEST ==========")
print("Device:", DEVICE)
print("Loading held-out writer-independent data...", flush=True)

X_test = np.load(DATA / "X_test.npy", allow_pickle=True)
y_test = np.load(DATA / "y_test.npy", allow_pickle=True)

indices = np.arange(len(X_test))
dataset = make_dataset(X_test, y_test, indices, config)

x13, valid_mask, targets = dataset.tensors
x6 = x13[:, :, CHANNELS].contiguous()

print("Test recordings:", len(targets))
print("Characters:", len(torch.unique(targets)))
print("Original input shape:", tuple(x13.shape))
print("Student input shape:", tuple(x6.shape))


def load_checkpoint(model, relative_path):
    checkpoint = torch.load(
        ROOT / relative_path,
        map_location="cpu",
        weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


@torch.inference_mode()
def evaluate_pytorch(model, signals):
    loader = DataLoader(
        TensorDataset(signals, valid_mask, targets),
        batch_size=32,
        shuffle=False
    )

    correct = 0
    total = 0

    for signals_batch, mask_batch, target_batch in loader:
        signals_batch = signals_batch.to(DEVICE)
        mask_batch = mask_batch.to(DEVICE)

        if DEVICE == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(signals_batch, mask_batch)
        else:
            logits = model(signals_batch, mask_batch)

        predictions = logits.argmax(dim=1).cpu()

        correct += int(
            (predictions == target_batch).sum().item()
        )
        total += len(target_batch)

    return 100.0 * correct / total


print("\nEvaluating 13-channel teacher...", flush=True)

teacher = load_checkpoint(
    IMUTransformerTeacher(input_channels=13),
    "results/teacher_fold0_15epochs/best_teacher.pt"
)

teacher_acc = evaluate_pytorch(teacher, x13)
print(f"Teacher accuracy: {teacher_acc:.2f}%")

del teacher
if DEVICE == "cuda":
    torch.cuda.empty_cache()


print("\nEvaluating supervised 6-channel student...", flush=True)

supervised = load_checkpoint(
    IMUStudent(),
    "results/student_6ch_supervised_v1/best_student.pt"
)

supervised_acc = evaluate_pytorch(supervised, x6)
print(f"Supervised accuracy: {supervised_acc:.2f}%")

del supervised


print("\nEvaluating distilled 6-channel student...", flush=True)

distilled = load_checkpoint(
    IMUStudent(),
    "results/student_6ch_distilled_v1/best_student.pt"
)

distilled_acc = evaluate_pytorch(distilled, x6)
print(f"Distilled accuracy: {distilled_acc:.2f}%")

del distilled


print("\nEvaluating fixed-shape ONNX models...", flush=True)

MODEL_DIR = ROOT / "results/student_6ch_onnx"

options = ort.SessionOptions()
options.intra_op_num_threads = 2

fp_session = ort.InferenceSession(
    str(MODEL_DIR / "student_embedded_fp32.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

q_session = ort.InferenceSession(
    str(MODEL_DIR / "student_embedded_int8_qdq.onnx"),
    sess_options=options,
    providers=["CPUExecutionProvider"]
)

lengths = valid_mask.sum(dim=1).numpy()
pool_lengths = (lengths + 15) // 16

pool_masks = (
    np.arange(16)[None, :] < pool_lengths[:, None]
).astype(np.float32)

x6_numpy = x6.numpy()
truth = targets.numpy()

fp_correct = 0
q_correct = 0
agreement = 0

for i in range(len(truth)):
    inputs = {
        "imu": x6_numpy[i:i+1],
        "pool_mask": pool_masks[i:i+1]
    }

    fp_logits = fp_session.run(None, inputs)[0]
    q_logits = q_session.run(None, inputs)[0]

    fp_pred = int(fp_logits.argmax())
    q_pred = int(q_logits.argmax())

    fp_correct += int(fp_pred == truth[i])
    q_correct += int(q_pred == truth[i])
    agreement += int(fp_pred == q_pred)

    if (i + 1) % 2000 == 0:
        print(f"Evaluated {i+1}/{len(truth)} recordings", flush=True)

fp_onnx_acc = 100.0 * fp_correct / len(truth)
int8_acc = 100.0 * q_correct / len(truth)
prediction_agreement = 100.0 * agreement / len(truth)

print("\n========== FINAL HELD-OUT RESULTS ==========")
print("Test samples:", len(truth))
print(f"13ch Transformer teacher:  {teacher_acc:.2f}%")
print(f"6ch supervised student:    {supervised_acc:.2f}%")
print(f"6ch distilled student:     {distilled_acc:.2f}%")
print(f"6ch embedded FP32 ONNX:    {fp_onnx_acc:.2f}%")
print(f"6ch embedded INT8 ONNX:    {int8_acc:.2f}%")

print(
    f"\nDistillation improvement: "
    f"{distilled_acc - supervised_acc:+.2f} pp"
)

print(
    f"Quantization difference: "
    f"{int8_acc - fp_onnx_acc:+.2f} pp"
)

print(
    f"INT8 vs FP32 prediction agreement: "
    f"{prediction_agreement:.2f}%"
)

results = {
    "dataset": "OnHW-chars",
    "split": "official_writer_independent_fold0_test",
    "samples": int(len(truth)),
    "num_classes": 52,
    "teacher_13ch_accuracy": teacher_acc,
    "supervised_student_6ch_accuracy": supervised_acc,
    "distilled_student_6ch_accuracy": distilled_acc,
    "embedded_fp32_onnx_accuracy": fp_onnx_acc,
    "embedded_int8_onnx_accuracy": int8_acc,
    "distillation_improvement_pp": (
        distilled_acc - supervised_acc
    ),
    "quantization_change_pp": (
        int8_acc - fp_onnx_acc
    ),
    "int8_fp32_prediction_agreement": prediction_agreement,
    "model_parameters": 228660,
    "embedded_int8_model_bytes": 268024,
}

output_path = OUT / "results.json"

output_path.write_text(
    json.dumps(results, indent=2)
)

print("\nSaved results:", output_path)
print("Official test evaluation complete!")

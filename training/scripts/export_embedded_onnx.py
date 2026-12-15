from pathlib import Path
from collections import Counter
import json

import numpy as np
import torch
import onnx
import onnxruntime as ort

from src.models.student import IMUStudent
from src.models.student_inference import IMUStudentEmbedded
from src.data.preprocess import transform

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/student_6ch_onnx"
OUT.mkdir(parents=True, exist_ok=True)

CHANNELS = [0, 1, 2, 6, 7, 8]

# Load the best distilled student.
checkpoint = torch.load(
    ROOT / "results/student_6ch_distilled_v1/best_student.pt",
    map_location="cpu",
    weights_only=True
)

student = IMUStudent()
student.load_state_dict(checkpoint["model_state_dict"])
student.eval()

embedded = IMUStudentEmbedded(student).cpu().eval()

# Fixed inference inputs
dummy_imu = torch.zeros(1, 256, 6)
dummy_mask = torch.ones(1, 16)

onnx_path = OUT / "student_embedded_fp32.onnx"

print("Exporting fixed-shape model...", flush=True)

torch.onnx.export(
    embedded,
    (dummy_imu, dummy_mask),
    str(onnx_path),
    input_names=["imu", "pool_mask"],
    output_names=["logits"],
    opset_version=18,
    dynamo=False,
    do_constant_folding=True
)

# Validate graph.
graph = onnx.load(str(onnx_path))
onnx.checker.check_model(graph)

ops = Counter(node.op_type for node in graph.graph.node)

print("\n========== EMBEDDED GRAPH ==========")
print("Total nodes:", len(graph.graph.node))

for op, count in sorted(ops.items()):
    print(f"{op:<22} {count}")

print("\nDynamic-shape-related operators:")
for op in ["Shape", "Range", "Gather", "Less"]:
    print(f"{op}: {ops[op]}")

print("\nModel size:", onnx_path.stat().st_size, "bytes")

# Verify actual inference on real recordings.
config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

with np.load(ROOT / config["split_file"]) as splits:
    indices = splits["val_indices"][:128]

X = np.load(
    ROOT / "datasets/onhw_indep_fold0/X_train.npy",
    allow_pickle=True
)

session = ort.InferenceSession(
    str(onnx_path),
    providers=["CPUExecutionProvider"]
)

max_difference = 0.0
agreement = 0

with torch.inference_mode():
    for i in indices:
        signal, mask = transform(X[int(i)], config)

        imu = signal[:, CHANNELS][None].astype(np.float32)

        length = int(mask.sum())
        reduced_length = (length + 15) // 16

        pool = (
            np.arange(16) < reduced_length
        )[None].astype(np.float32)

        reference = embedded(
            torch.from_numpy(imu),
            torch.from_numpy(pool)
        ).numpy()

        result = session.run(
            None,
            {"imu": imu, "pool_mask": pool}
        )[0]

        max_difference = max(
            max_difference,
            float(np.max(np.abs(reference - result)))
        )

        agreement += int(
            reference.argmax() == result.argmax()
        )

        if not np.allclose(
            reference, result,
            atol=1e-4,
            rtol=1e-4
        ):
            raise RuntimeError(
                f"Numerical mismatch at recording {i}"
            )

print("\n========== VERIFICATION ==========")
print("Recordings tested:", len(indices))
print("Maximum logit difference:", max_difference)
print(
    "Prediction agreement:",
    f"{100 * agreement / len(indices):.2f}%"
)
print("Exported model:", onnx_path)
print("\nEmbedded ONNX export successful!")

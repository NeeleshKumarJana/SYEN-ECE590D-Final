import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_teacher import make_dataset, run_epoch
from src.models.teacher import IMUTransformerTeacher
from src.models.student import IMUStudent

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3
TEMPERATURE = 3.0
ALPHA = 0.5
CHANNELS = [0, 1, 2, 6, 7, 8]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

with np.load(ROOT / config["split_file"]) as splits:
    train_idx = splits["train_indices"]
    val_idx = splits["val_indices"]

data_dir = ROOT / "datasets/onhw_indep_fold0"
X = np.load(data_dir / "X_train.npy", allow_pickle=True)
y = np.load(data_dir / "y_train.npy")

print("Preparing OnHW recordings...", flush=True)

full_train = make_dataset(X, y, train_idx, config)
full_val = make_dataset(X, y, val_idx, config)

train_x, train_mask, train_y = full_train.tensors
val_x, val_mask, val_y = full_val.tensors

# Load frozen 13-channel teacher.
checkpoint = torch.load(
    ROOT / "results/teacher_fold0_15epochs/best_teacher.pt",
    map_location="cpu",
    weights_only=True
)

teacher = IMUTransformerTeacher().cuda()
teacher.load_state_dict(checkpoint["model_state_dict"])
teacher.eval()

for parameter in teacher.parameters():
    parameter.requires_grad_(False)

print("Generating teacher soft targets...", flush=True)

# Cache soft targets so we do not run the
# large teacher during every student epoch.
cached_logits = []

with torch.inference_mode():
    for start in range(0, len(train_x), BATCH_SIZE):
        end = start + BATCH_SIZE

        batch_x = train_x[start:end].cuda()
        batch_mask = train_mask[start:end].cuda()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = teacher(batch_x, batch_mask)

        cached_logits.append(logits.float().cpu())

teacher_logits = torch.cat(cached_logits, dim=0)

assert teacher_logits.shape == (len(train_x), 52)
assert torch.isfinite(teacher_logits).all()

print("Teacher logits:", tuple(teacher_logits.shape))

# Free the large teacher before student training.
del teacher
torch.cuda.empty_cache()

train_data = TensorDataset(
    train_x[:, :, CHANNELS].contiguous(),
    train_mask,
    train_y,
    teacher_logits
)

val_data = TensorDataset(
    val_x[:, :, CHANNELS].contiguous(),
    val_mask,
    val_y
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=True,
    generator=torch.Generator().manual_seed(SEED)
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=True
)

# Reset seed before constructing student.
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

student = IMUStudent().cuda()

optimizer = torch.optim.AdamW(
    student.parameters(),
    lr=LR,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=1e-5
)

run_dir = ROOT / "results/student_6ch_distilled_v1"
run_dir.mkdir(parents=True, exist_ok=True)

run_config = {
    "method": "knowledge_distillation",
    "teacher": "13-channel IMUTransformerTeacher",
    "teacher_checkpoint": "results/teacher_fold0_15epochs/best_teacher.pt",
    "student": "6-channel IMUStudent",
    "temperature": TEMPERATURE,
    "cross_entropy_weight": ALPHA,
    "distillation_weight": 1 - ALPHA,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "learning_rate": LR,
    "scheduler": "CosineAnnealingLR",
    "seed": SEED,
    "channels": CHANNELS,
    "parameters": sum(p.numel() for p in student.parameters()),
    "official_test_evaluated": False
}

(run_dir / "run_config.json").write_text(
    json.dumps(run_config, indent=2)
)

best_acc = -1.0
best_epoch = 0

print("\n========== DISTILLATION TRAINING ==========")
print("GPU:", torch.cuda.get_device_name(0))
print("Teacher checkpoint epoch:", checkpoint["epoch"])
print("Student parameters:", run_config["parameters"])
print("Temperature:", TEMPERATURE)
print("Alpha:", ALPHA)

with (run_dir / "metrics.csv").open(
    "w", newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow([
        "epoch", "train_loss", "train_accuracy",
        "val_loss", "val_accuracy", "seconds"
    ])

    for epoch in range(1, EPOCHS + 1):
        start_time = time.perf_counter()
        student.train()

        total_loss = 0.0
        correct = 0
        total = 0

        for x, mask, target, soft_target in train_loader:
            x = x.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            soft_target = soft_target.cuda(non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student(x, mask)

            logits = logits.float()

            ce_loss = F.cross_entropy(logits, target)

            kd_loss = F.kl_div(
                F.log_softmax(logits / TEMPERATURE, dim=1),
                F.softmax(soft_target / TEMPERATURE, dim=1),
                reduction="batchmean"
            ) * (TEMPERATURE ** 2)

            loss = (
                ALPHA * ce_loss
                + (1 - ALPHA) * kd_loss
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), 1.0
            )
            optimizer.step()

            count = target.size(0)
            total += count
            total_loss += loss.item() * count
            correct += (logits.argmax(1) == target).sum().item()

        train_loss = total_loss / total
        train_acc = 100 * correct / total

        val_loss, val_acc = run_epoch(
            student, val_loader, None, False
        )

        scheduler.step()
        elapsed = round(time.perf_counter() - start_time, 1)

        writer.writerow([
            epoch, train_loss, train_acc,
            val_loss, val_acc, elapsed
        ])
        file.flush()

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train: {train_acc:.2f}% | "
            f"Val: {val_acc:.2f}% | "
            f"Val loss: {val_loss:.4f} | "
            f"Time: {elapsed}s",
            flush=True
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch

            torch.save({
                "model_state_dict": student.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_acc,
                "channel_indices": CHANNELS,
                "preprocess_config": config,
                "training_method": "knowledge_distillation"
            }, run_dir / "best_student.pt")

            print("Best distilled checkpoint saved!", flush=True)

print("\n========== DISTILLATION RESULTS ==========")
print("Best epoch:", best_epoch)
print(f"Best distilled accuracy: {best_acc:.2f}%")
print("Supervised baseline: 74.44%")
print(
    f"Distillation improvement: "
    f"{best_acc - 74.44:+.2f} percentage points"
)
print("Results saved:", run_dir)

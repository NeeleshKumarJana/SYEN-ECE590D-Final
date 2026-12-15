import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_teacher import make_dataset, run_epoch
from src.models.student import IMUStudent

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3

CHANNELS = [0, 1, 2, 6, 7, 8]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU unavailable")

config = json.loads(
    (ROOT / "configs/onhw_fold0_trainval.json").read_text()
)

with np.load(ROOT / config["split_file"]) as splits:
    train_idx = splits["train_indices"]
    val_idx = splits["val_indices"]

assert np.intersect1d(train_idx, val_idx).size == 0

data_dir = ROOT / "datasets/onhw_indep_fold0"

X = np.load(data_dir / "X_train.npy", allow_pickle=True)
y = np.load(data_dir / "y_train.npy")

print("Preparing six-channel student data...", flush=True)

def select_channels(dataset):
    signals, masks, targets = dataset.tensors

    return TensorDataset(
        signals[:, :, CHANNELS].contiguous(),
        masks,
        targets
    )

train_data = select_channels(
    make_dataset(X, y, train_idx, config)
)

val_data = select_channels(
    make_dataset(X, y, val_idx, config)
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

# Student is initialized randomly
model = IMUStudent(
    input_channels=6,
    num_classes=52
).cuda()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=0.01
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=1e-5
)

run_dir = ROOT / "results/student_6ch_supervised_v1"
run_dir.mkdir(parents=True, exist_ok=True)

run_config = {
    "model": "IMUStudent",
    "training_method": "supervised_from_scratch",
    "knowledge_distillation": False,
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "initial_lr": LR,
    "scheduler": "CosineAnnealingLR",
    "weight_decay": 0.01,
    "seed": SEED,
    "channels": CHANNELS,
    "parameters": sum(
        p.numel() for p in model.parameters()
    ),
    "train_samples": len(train_data),
    "validation_samples": len(val_data),
    "preprocess_config": "configs/onhw_fold0_trainval.json",
    "official_test_evaluated": False
}

(run_dir / "run_config.json").write_text(
    json.dumps(run_config, indent=2)
)

print("\n========== STUDENT TRAINING ==========")
print("GPU:", torch.cuda.get_device_name(0))
print("Student parameters:", run_config["parameters"])
print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))
print("Method: Supervised learning (NO distillation)")
print()

best_acc = -1.0
best_epoch = 0

with (run_dir / "metrics.csv").open(
    "w", newline=""
) as file:

    writer = csv.writer(file)
    writer.writerow([
        "epoch", "train_loss", "train_accuracy",
        "val_loss", "val_accuracy",
        "learning_rate", "seconds"
    ])

    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = run_epoch(
            model, train_loader, optimizer, True
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, None, False
        )

        scheduler.step()

        elapsed = round(time.perf_counter() - start, 1)

        writer.writerow([
            epoch, train_loss, train_acc,
            val_loss, val_acc,
            current_lr, elapsed
        ])
        file.flush()

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Train: {train_acc:.2f}% | "
            f"Val: {val_acc:.2f}% | "
            f"Val loss: {val_loss:.4f} | "
            f"LR: {current_lr:.6f} | "
            f"Time: {elapsed}s",
            flush=True
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_acc,
                "channel_indices": CHANNELS,
                "preprocess_config": config,
                "model_name": "IMUStudent",
                "training_method": "supervised"
            }, run_dir / "best_student.pt")

            print("Best student checkpoint saved!", flush=True)

print("\n========== FINAL RESULTS ==========")
print("Best epoch:", best_epoch)
print(f"Best validation accuracy: {best_acc:.2f}%")
print("Parameters:", run_config["parameters"])
print("Checkpoint:", run_dir / "best_student.pt")
print("Metrics:", run_dir / "metrics.csv")

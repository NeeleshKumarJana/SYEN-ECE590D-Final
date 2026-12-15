import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.preprocess import transform
from src.models.teacher import IMUTransformerTeacher

ROOT = Path(__file__).resolve().parents[1]


def make_dataset(X, y, indices, config):
    signals, masks, labels = [], [], []
    label_map = {
        label: i for i, label in enumerate(config["labels"])
    }

    for idx in indices:
        idx = int(idx)
        signal, mask = transform(X[idx], config)
        signals.append(signal)
        masks.append(mask)
        labels.append(label_map[str(y[idx])])

    return TensorDataset(
        torch.from_numpy(np.stack(signals)),
        torch.from_numpy(np.stack(masks)),
        torch.tensor(labels, dtype=torch.long)
    )


def run_epoch(model, loader, optimizer, training):
    model.train(training)
    loss_sum = 0.0
    correct = 0
    total = 0

    context = (
        torch.enable_grad()
        if training else torch.inference_mode()
    )

    with context:
        for batch_num, (x, mask, target) in enumerate(loader, 1):
            x = x.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x, mask)
                loss = torch.nn.functional.cross_entropy(
                    logits, target
                )

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )
                optimizer.step()

            total += target.size(0)
            loss_sum += loss.item() * target.size(0)
            correct += (logits.argmax(1) == target).sum().item()

            if training and batch_num % 150 == 0:
                print(
                    f"  Batch {batch_num}/{len(loader)}",
                    flush=True
                )

    return loss_sum / total, 100 * correct / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--run-name", default="teacher_fold0_pilot"
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    config = json.loads(
        (ROOT / "configs/onhw_fold0_trainval.json").read_text()
    )

    split_path = ROOT / config["split_file"]

    with np.load(split_path) as split:
        train_idx = split["train_indices"]
        val_idx = split["val_indices"]

    assert np.intersect1d(train_idx, val_idx).size == 0

    data_dir = ROOT / "datasets/onhw_indep_fold0"

    X = np.load(
        data_dir / "X_train.npy", allow_pickle=True
    )
    y = np.load(data_dir / "y_train.npy")

    print("Preparing real OnHW data...", flush=True)

    train_data = make_dataset(X, y, train_idx, config)
    val_data = make_dataset(X, y, val_idx, config)

    print(
        f"Train: {len(train_data)} | "
        f"Validation: {len(val_data)}",
        flush=True
    )

    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(42)
    )

    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    model = IMUTransformerTeacher().cuda()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4,
        weight_decay=0.01
    )

    output = ROOT / "results" / args.run_name
    output.mkdir(parents=True, exist_ok=True)

    (output / "run_config.json").write_text(
        json.dumps({
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": 42,
            "learning_rate": 1e-4,
            "precision": "bfloat16",
            "model": "IMUTransformerTeacher",
            "parameters": sum(
                p.numel() for p in model.parameters()
            ),
            "dataset": "OnHW-chars independent fold 0"
        }, indent=2)
    )

    best_acc = -1.0

    with (output / "metrics.csv").open(
        "w", newline=""
    ) as file:

        writer = csv.writer(file)
        writer.writerow([
            "epoch", "train_loss", "train_accuracy",
            "val_loss", "val_accuracy", "seconds"
        ])

        print(
            "GPU:", torch.cuda.get_device_name(0),
            flush=True
        )

        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()

            train_loss, train_acc = run_epoch(
                model, train_loader, optimizer, True
            )

            val_loss, val_acc = run_epoch(
                model, val_loader, optimizer, False
            )

            elapsed = round(time.perf_counter() - start, 1)

            writer.writerow([
                epoch, train_loss, train_acc,
                val_loss, val_acc, elapsed
            ])
            file.flush()

            print(
                f"Epoch {epoch}/{args.epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Train accuracy: {train_acc:.2f}% | "
                f"Val loss: {val_loss:.4f} | "
                f"Val accuracy: {val_acc:.2f}% | "
                f"Time: {elapsed}s",
                flush=True
            )

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "preprocess_config": config
                }, output / "best_teacher.pt")

                print("Best checkpoint saved!", flush=True)

    print(
        f"Training completed. Best accuracy: "
        f"{best_acc:.2f}%"
    )


if __name__ == "__main__":
    main()

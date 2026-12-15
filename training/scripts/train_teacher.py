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


def make_tensors(X, y, indices, config):
    x_list, mask_list, labels = [], [], []
    label_to_id = {label: i for i, label in enumerate(config['labels'])}
    for idx in indices:
        signal, mask = transform(X[int(idx)], config)
        x_list.append(signal)
        mask_list.append(mask)
        labels.append(label_to_id[str(y[int(idx)])])
    return TensorDataset(
        torch.from_numpy(np.stack(x_list)),
        torch.from_numpy(np.stack(mask_list)),
        torch.tensor(labels, dtype=torch.long),
    )


def run_epoch(model, loader, optimizer, device, training):
    model.train(training)
    total_loss = total_correct = total_seen = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch_num, (x, mask, targets) in enumerate(loader, 1):
            x = x.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = model(x, mask)
                loss = torch.nn.functional.cross_entropy(logits, targets)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_seen += targets.size(0)
            total_loss += loss.item() * targets.size(0)
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            if training and batch_num % 150 == 0:
                print(f'  Trained {batch_num}/{len(loader)} batches', flush=True)
    return total_loss / total_seen, 100 * total_correct / total_seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--run-name', default='teacher_fold0_pilot')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Stop before training on CPU.')
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False

    data = ROOT / 'datasets' / 'onhw_indep_fold0'
    config = json.loads((ROOT / 'configs' / 'onhw_fold0_trainval.json').read_text())
    assert config['max_length'] == 256 and config['channels'] == 13
    with np.load(ROOT / config['split_file']) as split:
        train_idx = split['train_indices']
        val_idx = split['val_indices']
    X = np.load(data / 'X_train.npy', allow_pickle=True)
    y = np.load(data / 'y_train.npy')
    assert not np.intersect1d(train_idx, val_idx).size
    print('Preprocessing training and validation in RAM...', flush=True)
    train_dataset = make_tensors(X, y, train_idx, config)
    val_dataset = make_tensors(X, y, val_idx, config)
    print(f'Train: {len(train_dataset):,} | Val: {len(val_dataset):,} | Official test: NOT LOADED', flush=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=True,
                              generator=torch.Generator().manual_seed(42))
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True)
    device = torch.device('cuda')
    model = IMUTransformerTeacher().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

    run_dir = ROOT / 'results' / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'run_config.json').write_text(json.dumps({
        'seed': 42, 'epochs': args.epochs, 'batch_size': args.batch_size,
        'optimizer': 'AdamW', 'lr': 1e-4, 'weight_decay': 0.01,
        'precision': 'bfloat16 mixed', 'torch_version': torch.__version__,
        'dataset_config': 'configs/onhw_fold0_trainval.json',
        'model': 'IMUTransformerTeacher (12.48M parameters)'
    }, indent=2))
    best_acc = -1
    with (run_dir / 'metrics.csv').open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=[
            'epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 'seconds'
        ])
        writer.writeheader()
        print(f'GPU: {torch.cuda.get_device_name(0)}', flush=True)
        for epoch in range(1, args.epochs + 1):
            start = time.perf_counter()
            train_loss, train_acc = run_epoch(model, train_loader, optimizer, device, True)
            val_loss, val_acc = run_epoch(model, val_loader, optimizer, device, False)
            seconds = round(time.perf_counter() - start, 1)
            writer.writerow({
                'epoch': epoch, 'train_loss': round(train_loss, 5),
                'train_accuracy': round(train_acc, 3), 'val_loss': round(val_loss, 5),
                'val_accuracy': round(val_acc, 3), 'seconds': seconds
            })
            fp.flush()
            print(f'Epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} '
                  f'train_acc={train_acc:.2f}% | val_loss={val_loss:.4f} '
                  f'val_acc={val_acc:.2f}% | elapsed={seconds}s', flush=True)
            if val_acc > best_acc:
                best_acc = val_acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'epoch': epoch, 'val_accuracy': val_acc,
                    'model_config': {'input_channels': 13, 'num_classes': 52,
                                     'd_model': 320, 'num_layers': 10},
                    'preprocess_config': config
                }, run_dir / 'best_teacher.pt')
                print('  Saved improved checkpoint.', flush=True)
    print(f'Done. Best validation accuracy: {best_acc:.2f}%', flush=True)
    print(f'Results: {run_dir}', flush=True)


if __name__ == '__main__':
    main()

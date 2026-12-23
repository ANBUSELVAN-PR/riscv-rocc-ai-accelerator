#!/usr/bin/env python3
"""Train a reproducible 784->16->10 MLP on MNIST, Fashion-MNIST, or KMNIST.

Reuses the same model architecture and training hyperparameters across datasets,
so that results are comparable. Saves a checkpoint plus a JSON training report.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    import torchvision
    from torchvision import datasets, transforms
except ImportError:  # pragma: no cover
    torch = None

DATASETS = {
    "mnist": datasets.MNIST,
    "fashion-mnist": datasets.FashionMNIST,
    "kmnist": datasets.KMNIST,
}

# Dataset-specific normalization statistics (computed over the training split).
NORMALIZATION = {
    "mnist": {"mean": 0.1307, "std": 0.3081},
    "fashion-mnist": {"mean": 0.2860, "std": 0.3530},
    "kmnist": {"mean": 0.1909, "std": 0.3493},
}


class TinyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
        "correct": float(correct),
        "count": float(count),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 784-16-10 TinyML MLP")
    parser.add_argument(
        "--dataset",
        type=str,
        default="mnist",
        choices=list(DATASETS.keys()),
        help="Dataset to train on",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, default=Path("data/tinyml"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("sw/model/checkpoints/tinyml_{dataset}.pt"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("sw/model/checkpoints/tinyml_{dataset}.json"),
    )
    parser.add_argument("--evaluate-only", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if torch is None:
        print("[ERROR] PyTorch and torchvision are required", file=sys.stderr)
        return 1

    dataset_cls = DATASETS[args.dataset]
    norm = NORMALIZATION[args.dataset]

    args.checkpoint = Path(str(args.checkpoint).replace("{dataset}", args.dataset))
    args.report = Path(str(args.report).replace("{dataset}", args.dataset))

    set_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((norm["mean"],), (norm["std"],)),
    ])

    try:
        train_dataset = dataset_cls(root=args.data_dir, train=True, download=True, transform=transform)
        test_dataset = dataset_cls(root=args.data_dir, train=False, download=True, transform=transform)
    except Exception as exc:
        print(f"[ERROR] {args.dataset} dataset access failed: {exc}", file=sys.stderr)
        return 3

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, generator=generator,
                              pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=(device.type == "cuda"))

    model = TinyMLP().to(device)

    if args.evaluate_only is not None:
        checkpoint = torch.load(args.evaluate_only, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate(model, test_loader, device)
        print(f"[EVALUATE] checkpoint={args.evaluate_only} "
              f"loss={test_metrics['loss']:.6f} accuracy={test_metrics['accuracy']:.6%}")
        return 0

    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    started_at = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        correct = 0
        count = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
        train_metrics = {
            "epoch": epoch,
            "loss": epoch_loss / count,
            "train_accuracy": correct / count,
        }
        history.append(train_metrics)
        print(f"[TRAIN] dataset={args.dataset} epoch={epoch}/{args.epochs} "
              f"loss={train_metrics['loss']:.6f} train_accuracy={train_metrics['train_accuracy']:.6%}")

    test_metrics = evaluate(model, test_loader, device)
    elapsed_seconds = time.time() - started_at

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)

    checkpoint_payload: Dict[str, Any] = {
        "format_version": 1,
        "model_name": "TinyMLP",
        "dataset": args.dataset,
        "architecture": {"input_features": 784, "hidden_features": 16, "output_features": 10},
        "model_state_dict": model.state_dict(),
        "seed": args.seed,
        "training_config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "optimizer": "Adam",
            "loss": "CrossEntropyLoss",
            "normalize_mean": norm["mean"],
            "normalize_std": norm["std"],
        },
        "test_metrics": test_metrics,
    }
    torch.save(checkpoint_payload, args.checkpoint)

    report_payload: Dict[str, Any] = {
        "format_version": 1,
        "model_name": "TinyMLP",
        "dataset": args.dataset,
        "architecture": checkpoint_payload["architecture"],
        "training_config": checkpoint_payload["training_config"],
        "seed": args.seed,
        "device": str(device),
        "dataset_info": {
            "name": args.dataset,
            "train_samples": len(train_dataset),
            "test_samples": len(test_dataset),
            "data_dir": str(args.data_dir),
        },
        "history": history,
        "test": test_metrics,
        "elapsed_seconds": elapsed_seconds,
    }
    args.report.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    print(f"[TEST] dataset={args.dataset} loss={test_metrics['loss']:.6f} "
          f"accuracy={test_metrics['accuracy']:.6%}")
    print(f"[OK] Saved checkpoint -> {args.checkpoint}")
    print(f"[OK] Saved training report -> {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

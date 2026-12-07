"""Fit the independent CNN using training images and select weights on validation."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from common import DATA_PATH, RUN_PATH, positive_int, write_json
from evaluation.classifier import SketchClassifier
from runtime import (
    QuickDraw,
    environment,
    git_commit,
    normalize,
    pick_device,
    run_lock,
    torch_save,
)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    count, correct = 0, 0
    loss = 0.0
    for images, labels in loader:
        labels = labels.to(device)
        logits = model(images.to(device))
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += len(labels)
    return correct / count, loss / count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--run-dir", type=Path, default=RUN_PATH)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", default=20, type=positive_int)
    parser.add_argument("--batch-size", default=128, type=positive_int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()
    data = QuickDraw(args.data)
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    net = SketchClassifier().to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    loaders = {}
    for split in ("train", "val"):
        images, labels = data.split(split)
        loaders[split] = DataLoader(
            TensorDataset(normalize(images), torch.from_numpy(labels)), batch_size=args.batch_size,
            shuffle=split == "train", generator=torch.Generator().manual_seed(args.seed),
        )
    directory = args.run_dir / "classifier"
    with run_lock(directory):
        if (directory / "training.json").is_file():
            raise FileExistsError(f"Classifier run already finished in {directory}")
        best = (-1.0, float("-inf"))
        history = []
        for epoch in range(1, args.epochs + 1):
            net.train()
            for images, labels in loaders["train"]:
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(images.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
            accuracy, val_loss = validate(net, loaders["val"], device)
            row = {"epoch": epoch, "val_accuracy": accuracy, "val_cross_entropy": val_loss}
            history.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
            if (accuracy, -val_loss) > best:
                best = accuracy, -val_loss
                metadata = {
                    **row, "seed": args.seed, "dataset_sha256": data.fingerprint,
                    "git_commit": git_commit(), "environment": environment(device),
                }
                torch_save(directory / "best.pt", {"format": 1, "model": net.state_dict(), "metadata": metadata})
        write_json(directory / "training.json", {"best": metadata, "history": history})


if __name__ == "__main__":
    main()

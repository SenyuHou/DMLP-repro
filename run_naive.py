"""Train paired CIFAR-10 ResNet-18 models on purified and noisy targets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.models import resnet18
from tqdm import tqdm

from run_purifier import CLASSES, seed_everything, sha256, write_json


def augment(images):
    batch, _, height, width = images.shape
    device = images.device
    images = F.pad(images, (4, 4, 4, 4), mode="reflect").permute(0, 2, 3, 1)
    shifts = torch.randint(9, (2, batch, 1), device=device)
    y = shifts[0] + torch.arange(height, device=device)
    x = shifts[1] + torch.arange(width, device=device)
    crop = images[torch.arange(batch, device=device)[:, None, None],
                  y[:, :, None], x[:, None, :]].permute(0, 3, 1, 2)
    flip = torch.rand(batch, 1, 1, 1, device=device) < 0.5
    return torch.where(flip, crop.flip((3,)), crop)


def image_tensor(dataset, indices=None):
    images = dataset.data if indices is None else dataset.data[indices]
    return torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()


def classifier():
    model = resnet18(num_classes=CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def train(args, images, targets, tag, mean, std):
    seed_everything(args.seed)
    model = classifier().to(args.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        loss_sum = torch.zeros((), device=args.device)
        batches = torch.randperm(len(images), generator=generator).split(args.batch_size)
        description = f"ResNet-18 {tag} train {epoch + 1}/{args.epochs}"
        with tqdm(batches, desc=description, unit="batch", leave=False,
                  dynamic_ncols=True, disable=None) as progress:
            for indices in progress:
                batch = images[indices].to(args.device, dtype=torch.float32) / 255
                batch = (augment(batch) - mean) / std
                labels = targets[indices].to(args.device)
                optimizer.zero_grad()
                logits = model(batch)
                loss = -(labels * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
                loss.backward()
                optimizer.step()
                loss_sum += loss.detach() * len(batch)
        schedule.step()
        entry = {"targets": tag, "epoch": epoch + 1, "loss": loss_sum.item() / len(images)}
        print(json.dumps(entry, allow_nan=False), flush=True)
    model = model.cpu()
    torch.save(model.state_dict(), args.output / (tag + "_resnet18.pt"))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")

    with np.load(args.labels, allow_pickle=False) as content:
        train_ids = content["train_indices"]
        meta_ids = content["meta_indices"]
        noisy = torch.from_numpy(content["noisy_labels"]).long()
        soft = torch.from_numpy(content["soft_labels"])
    for name, indices in (("train", train_ids), ("meta", meta_ids)):
        if (indices.ndim != 1 or indices.size == 0 or indices.dtype.kind not in "iu"
                or indices.min() < 0 or indices.max() >= 50000
                or np.unique(indices).size != len(indices)):
            raise ValueError(f"Invalid {name} indices")
    if np.intersect1d(train_ids, meta_ids).size:
        raise ValueError("Downstream training overlaps with the clean meta split")
    if (soft.shape != (len(train_ids), CLASSES) or noisy.shape != (len(train_ids),)
            or noisy.min() < 0 or noisy.max() >= CLASSES or not torch.isfinite(soft).all()
            or soft.min() < 0 or soft.max() > 1 or (soft.sum(1) - 1).abs().max() > 1e-6):
        raise ValueError("Invalid probability matrix or noisy labels")

    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "arguments.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "argv": [sys.executable, *sys.argv],
        "labels_sha256": sha256(args.labels),
    })
    local = CIFAR10(args.data_root, train=True, download=False)
    images = image_tensor(local, train_ids)
    del local
    # Use normalization statistics computed only from the selected training images.
    image_stats = images.float() / 255
    mean = image_stats.mean((0, 2, 3)).view(1, 3, 1, 1).to(args.device)
    std = image_stats.std((0, 2, 3)).view(1, 3, 1, 1).to(args.device)
    del image_stats
    write_json(args.output / "normalization.json", {
        "mean": mean.flatten().tolist(), "std": std.flatten().tolist(),
    })
    models = {
        "purified": train(args, images, soft, "purified", mean, std),
        "noisy": train(args, images, F.one_hot(noisy, CLASSES).float(), "noisy", mean, std),
    }

    # Both final checkpoints are fixed before the test dataset is opened.
    test = CIFAR10(args.data_root, train=False, download=False)
    test_images = image_tensor(test)
    test_labels = torch.tensor(test.targets)
    results = {}
    with torch.no_grad():
        for tag, model in models.items():
            model = model.to(args.device).eval()
            predictions = []
            batches = test_images.split(args.batch_size)
            with tqdm(batches, desc=f"ResNet-18 {tag} test", unit="batch",
                      dynamic_ncols=True, disable=None) as progress:
                for batch in progress:
                    batch = batch.to(args.device, dtype=torch.float32) / 255
                    logits = model((batch - mean) / std)
                    predictions.append(logits.argmax(dim=1).cpu())
            predictions = torch.cat(predictions)
            results[tag + "_test_accuracy_pct"] = 100 * (predictions == test_labels).float().mean().item()
            np.save(args.output / (tag + "_test_predictions.npy"), predictions.numpy())
            model.cpu()
    write_json(args.output / "metrics.json", results)
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    main()

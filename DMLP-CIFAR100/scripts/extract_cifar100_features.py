"""Cache ordered, unit-L2 CIFAR-100 backbone features once."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR100

from _common import fixed_split, sha256, write_json
from _simclr import PIXEL_MEAN, PIXEL_STD, encoder_for, infer_features, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--test-limit", type=int, default=10000)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.test_limit <= 10000:
        parser.error("Invalid extraction batch size or test limit")

    ckpt = load_checkpoint(args.checkpoint)
    config = ckpt["config"]
    full = config["train_limit"] == 50000 and args.test_limit == 10000
    if full and (config.get("image_limit") is not None or config.get("max_steps") is not None):
        parser.error("Use a completed pretraining checkpoint for the full feature cache")
    device = torch.device(args.device)
    encoder, dim = encoder_for(config["backbone"])
    encoder.load_state_dict(ckpt["backbone"])
    encoder.requires_grad_(False).to(device).eval()
    train = CIFAR100(args.data_root, train=True, download=False)
    test = CIFAR100(args.data_root, train=False, download=False)
    train_rows = config["train_limit"]
    test_rows = args.test_limit
    train_ids, meta_ids = fixed_split(train_rows, config["meta_size"], config["split_seed"])
    if (not np.array_equal(train_ids, ckpt["train_indices"])
            or not np.array_equal(meta_ids, ckpt["meta_indices"])):
        raise ValueError("Checkpoint split does not match its recorded split configuration")

    args.output.mkdir(parents=True, exist_ok=False)
    train_labels = np.asarray(train.targets[:train_rows], dtype=np.int64)
    for name, dataset, limit in (("train", train, train_rows), ("test", test, test_rows)):
        print(f"Extracting {name}: {limit} images in official row order", flush=True)
        features = infer_features(encoder, dataset.data[:limit], args.batch_size, device)
        np.save(args.output / f"{name}_features.npy", features)
    np.save(args.output / "train_labels_clean.npy", train_labels)
    np.save(args.output / "meta_labels_clean.npy", train_labels[meta_ids])
    np.save(args.output / "test_labels.npy", np.asarray(test.targets[:test_rows], dtype=np.int64))
    np.savez(args.output / "split_indices.npz", train_indices=train_ids, meta_indices=meta_ids,
             test_indices=np.arange(test_rows, dtype=np.int64))
    manifest = {
        "dataset": "cifar100", "classes": 100, "train_rows": train_rows, "test_rows": test_rows,
        "feature_dim": dim, "backbone": config["backbone"],
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": sha256(args.checkpoint),
        "checkpoint_epoch": ckpt["epoch"], "pretrain_scope": config["pretrain_scope"],
        "pretrain_seed": config["seed"], "pretrain_image_count": ckpt["pretrain_image_count"],
        "split_seed": config["split_seed"], "meta_size": len(meta_ids),
        "sample_order": "official CIFAR-100 pickle row order, zero-based split indices",
        "feature_output": "global average-pooled backbone output before projection",
        "feature_normalization": "per-image L2 over feature dimension",
        "preprocessing": {"size": 32, "pixel_scale": "1/255", "mean": PIXEL_MEAN, "std": PIXEL_STD},
        "batch_size": args.batch_size, "device": args.device,
        "sha256": {path.name: sha256(path) for path in sorted(args.output.iterdir())},
    }
    write_json(args.output / "feature_metadata.json", manifest)
    print(f"Feature cache saved to {args.output}", flush=True)


if __name__ == "__main__":
    main()

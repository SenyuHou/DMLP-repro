"""Audit a frozen CIFAR-100 cache and evaluate clean-label kNN and linear probes."""

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from _common import PROJECT, config_record, label_array, load_npy, load_split, read_json, set_seed, sha256, verified, write_json
from _simclr import load_checkpoint
from _simclr_monitor import weighted_knn_predict


def log_summary(path, checkpoint_epoch):
    if path is None or not path.is_file():
        return {"status": "not_found", "path": str(path) if path is not None else None}
    contents = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        rows = json.loads(contents)
    else:
        rows = []
        for line in contents.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                try:
                    row = ast.literal_eval(line)
                except (ValueError, SyntaxError):
                    continue
            rows.append(row)
    if not isinstance(rows, list):
        rows = [rows]
    rows = sorted((row for row in rows if isinstance(row, dict) and isinstance(row.get("epoch"), int)),
                  key=lambda row: row["epoch"])
    return {
        "status": "read" if rows else "no_epoch_records",
        "path": str(path.resolve()), "sha256": sha256(path), "epoch_records": len(rows),
        "first": rows[0] if rows else None, "last": rows[-1] if rows else None,
        "checkpoint_epoch_record": next((row for row in reversed(rows)
                                         if row["epoch"] == checkpoint_epoch), None),
    }


def checkpoint_provenance(args, manifest, train_ids, meta_ids):
    recorded = manifest.get("checkpoint")
    path = args.checkpoint or (Path(recorded) if recorded else None)
    fingerprint = manifest.get("checkpoint_sha256")
    checkpoint_epoch = manifest.get("checkpoint_epoch")
    result = {"status": "not_found", "recorded_path": recorded, "expected_sha256": fingerprint,
              "recorded_epoch": checkpoint_epoch}
    if path is not None and path.is_file():
        digest = sha256(path)
        if fingerprint and digest != fingerprint:
            raise ValueError("Checkpoint SHA-256 differs from the feature manifest")
        ckpt = load_checkpoint(path)
        if (checkpoint_epoch is not None and ckpt["epoch"] != checkpoint_epoch
                or ckpt["config"]["backbone"] != manifest["backbone"]
                or not np.array_equal(ckpt["train_indices"], train_ids)
                or not np.array_equal(ckpt["meta_indices"], meta_ids)):
            raise ValueError("Checkpoint epoch, backbone or split differs from the feature cache")
        checkpoint_epoch = ckpt["epoch"]
        result.update(status="verified" if fingerprint else "read", path=str(path.resolve()), sha256=digest,
                      epoch=checkpoint_epoch, steps=ckpt.get("steps"), config=ckpt["config"],
                      has_projection_head="projection_head" in ckpt, has_optimizer="optimizer" in ckpt)
    elif args.checkpoint is not None:
        raise FileNotFoundError(args.checkpoint)
    log = args.training_log
    if log is None and path is not None:
        log = next((path.parent / name for name in ("training_metrics.jsonl", "training_metrics.json")
                    if (path.parent / name).is_file()), None)
    if args.training_log is not None and not args.training_log.is_file():
        raise FileNotFoundError(args.training_log)
    return result, log_summary(log, checkpoint_epoch)


def feature_statistics(features, rows, dimension):
    if features.shape != (rows, dimension) or features.dtype.kind != "f":
        raise ValueError(f"Expected {rows} floating-point feature rows with dimension {dimension}")
    norms = np.empty(rows, dtype=np.float64)
    sums = np.zeros(dimension, dtype=np.float64)
    square_sums = np.zeros_like(sums)
    for start in range(0, rows, 1024):
        block = np.asarray(features[start:start + 1024], dtype=np.float64)
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite feature values in batch starting at row {start}")
        norms[start:start + len(block)] = np.linalg.norm(block, axis=1)
        sums += block.sum(axis=0)
        square_sums += np.square(block).sum(axis=0)
    dim_mean = sums / rows
    dim_var = np.maximum(square_sums / rows - np.square(dim_mean), 0)
    quantiles = np.percentile(norms, (0, 1, 5, 50, 95, 99, 100))
    summary = {
        "shape": [rows, dimension], "dtype": str(features.dtype), "global_mean": float(dim_mean.mean()),
        "global_variance": float((square_sums / rows).mean() - dim_mean.mean() ** 2),
        "per_dimension_variance_mean": float(dim_var.mean()), "near_constant_dimensions": int((dim_var < 1e-12).sum()),
        "row_l2": {name: float(value) for name, value in zip(
            ("min", "p01", "p05", "median", "p95", "p99", "max"), quantiles)},
        "row_l2_mean": float(norms.mean()), "row_l2_std": float(norms.std()),
        "zero_rows": int((norms == 0).sum()), "unit_rows_atol_1e-5": int((np.abs(norms - 1) <= 1e-5).sum()),
    }
    return summary, {"dimension_mean": dim_mean, "dimension_variance": dim_var, "row_l2": norms}


def score(predicted, target, classes):
    counts = np.bincount(predicted, minlength=classes)
    return {
        "samples": len(target), "accuracy_pct": float(100 * (predicted == target).mean()),
        "predicted_classes": int(np.count_nonzero(counts)),
        "dominant_class_id": int(counts.argmax()), "dominant_class_pct": float(100 * counts.max() / len(target)),
    }


def tensor_features(features, device):
    return torch.as_tensor(np.array(features, dtype=np.float32, copy=True), device=device)


@torch.no_grad()
def predict_batches(features, batch_size, device, predictor):
    output = []
    for start in range(0, len(features), batch_size):
        batch = tensor_features(features[start:start + batch_size], device)
        output.append(predictor(batch).cpu().numpy())
    return np.concatenate(output)


def fit_linear(features, labels, classes, args, device):
    model = torch.nn.Linear(features.shape[1], classes).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.linear_lr, momentum=0.9)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.linear_epochs)
    generator = torch.Generator().manual_seed(args.seed)
    losses = []
    with tqdm(range(args.linear_epochs), desc="Frozen-feature linear probe", unit="epoch", disable=None) as progress:
        for _ in progress:
            total_loss = torch.zeros((), device=device)
            for indices in torch.randperm(len(features), generator=generator).split(args.linear_batch_size):
                indices = indices.to(device)
                optimizer.zero_grad()
                loss = F.cross_entropy(model(features[indices]), labels[indices])
                loss.backward()
                optimizer.step()
                total_loss += loss.detach() * len(indices)
            schedule.step()
            value = total_loss.item() / len(features)
            if not math.isfinite(value):
                raise ValueError("Nonfinite linear probe loss")
            losses.append(value)
    return model.eval(), losses


def run(args):
    path = args.features / "feature_metadata.json"
    manifest = read_json(path)
    if manifest["dataset"] != "cifar100" or manifest["classes"] != 100:
        raise ValueError("Expected a CIFAR-100 feature cache")
    hashes = manifest["sha256"]
    classes = manifest["classes"]
    train_rows, test_rows, dim = (manifest[key] for key in ("train_rows", "test_rows", "feature_dim"))
    split = verified(args.features, "split_indices.npz", hashes["split_indices.npz"])
    train_ids, meta_ids = load_split(split, train_rows)
    with np.load(split, allow_pickle=False) as bundle:
        if not np.array_equal(bundle["test_indices"], np.arange(test_rows)):
            raise ValueError("Test row indices do not match the feature order")
    checkpoint, log = checkpoint_provenance(args, manifest, train_ids, meta_ids)

    def read_feature(name):
        return load_npy(verified(args.features, name, hashes[name]), mmap_mode="r")

    train_features = read_feature("train_features.npy")
    test_features = read_feature("test_features.npy")
    train_labels = label_array(read_feature("train_labels_clean.npy"), train_rows, classes)
    test_labels = label_array(read_feature("test_labels.npy"), test_rows, classes)
    meta_labels = label_array(read_feature("meta_labels_clean.npy"), len(meta_ids), classes)
    if not np.array_equal(meta_labels, train_labels[meta_ids]):
        raise ValueError("Meta validation labels do not match the fixed split")
    train_stats, train_arrays = feature_statistics(train_features, train_rows, dim)
    test_stats, test_arrays = feature_statistics(test_features, test_rows, dim)

    set_seed(args.seed)
    device = torch.device(args.device)
    x = tensor_features(train_features[train_ids], device)
    y = torch.as_tensor(train_labels[train_ids], device=device)
    reference = F.normalize(x[:args.knn_reference_size or len(x)], dim=1)
    reference_labels = y[:len(reference)]
    k = min(args.knn_k, len(reference))
    model, losses = fit_linear(x, y, classes, args, device)
    summary = {
        "config": config_record(args), "feature_manifest_sha256": sha256(path),
        "feature_metadata": manifest, "checkpoint": checkpoint, "simclr_training_log": log,
        "feature_statistics": {"train": train_stats, "test": test_stats},
        "split_sizes": {"probe_train": len(train_ids), "meta_validation": len(meta_ids), "test": test_rows},
        "knn": {"k": k, "temperature": args.knn_temperature, "reference_samples": len(reference)},
        "linear_probe": {"epochs": args.linear_epochs, "optimizer": "SGD momentum 0.9, cosine decay",
                         "train_cross_entropy_by_epoch": losses},
    }
    for key, features, labels in (("meta_validation", train_features[meta_ids], meta_labels),
                                  ("test", test_features, test_labels)):
        knn = predict_batches(features, args.eval_batch_size, device, lambda batch: weighted_knn_predict(
            F.normalize(batch, dim=1), reference, reference_labels, k, args.knn_temperature, classes
        ))
        linear = predict_batches(features, args.eval_batch_size, device, lambda batch: model(batch).argmax(dim=1))
        summary["knn"][key] = score(knn, labels, classes)
        summary["linear_probe"][key] = score(linear, labels, classes)

    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "feature_statistics.npz", **{
        f"{split_name}_{key}": value
        for split_name, arrays in (("train", train_arrays), ("test", test_arrays))
        for key, value in arrays.items()
    })
    write_json(args.output / "feature_diagnostics.json", summary)
    for probe in ("knn", "linear_probe"):
        result = summary[probe]
        print(f"{probe}: meta={result['meta_validation']['accuracy_pct']:.2f}% "
              f"test={result['test']['accuracy_pct']:.2f}%", flush=True)
    print(f"Saved diagnostics: {args.output / 'feature_diagnostics.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=PROJECT / "features/cifar100")
    parser.add_argument("--output", type=Path, required=True, help="new directory for this diagnosis")
    parser.add_argument("--checkpoint", type=Path, help="trusted local checkpoint if relocated")
    parser.add_argument("--training-log", type=Path, help="override the SimCLR epoch log path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--knn-k", type=int, default=20)
    parser.add_argument("--knn-temperature", type=float, default=0.07)
    parser.add_argument("--knn-reference-size", type=int, default=0, help="0 uses all non-meta train samples")
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--linear-epochs", type=int, default=100)
    parser.add_argument("--linear-batch-size", type=int, default=512)
    parser.add_argument("--linear-lr", type=float, default=0.5)
    args = parser.parse_args()
    if (min(args.knn_k, args.eval_batch_size, args.linear_epochs, args.linear_batch_size) < 1
            or min(args.knn_reference_size, args.seed) < 0 or not math.isfinite(args.knn_temperature)
            or not math.isfinite(args.linear_lr) or min(args.knn_temperature, args.linear_lr) <= 0):
        parser.error("Invalid probe configuration")
    if args.output.exists():
        parser.error("--output must be a new directory")
    run(args)


if __name__ == "__main__":
    main()

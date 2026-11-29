"""Evaluate exported labels and EAC without running any training."""

import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from _common import label_array, load_npy, load_split, read_json, sha256, verified, write_json


def percentage(correct, total):
    return 100 * int(correct) / int(total) if total else None


def confusion(truth, predictions, classes):
    return np.bincount(classes * truth + predictions, minlength=classes ** 2).reshape(classes, classes)


def test_predictions(features, checkpoint, device, batch_size):
    state = torch.load(checkpoint, map_location="cpu")
    weight, bias = state["weight"].to(device), state["bias"].to(device)
    outputs = []
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            values = np.array(features[start:start + batch_size], dtype=np.float32, copy=True)
            batch = torch.from_numpy(values).to(device)
            outputs.append(torch.nn.functional.linear(batch, weight, bias).argmax(1).cpu().numpy())
    return np.concatenate(outputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--correction", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")

    manifest_file = args.features / "feature_metadata.json"
    cache = read_json(manifest_file)
    run = read_json(args.correction / "correction_metadata.json")
    if (sha256(manifest_file) != run["cache_manifest_sha256"]
            or sha256(args.noisy_labels) != run["noisy_labels_sha256"]):
        raise ValueError("Evaluation cache or noisy label file differs from training")
    output_hash = run["output_sha256"]
    hashes = cache["sha256"]
    classes = cache["classes"]
    split = verified(args.features, "split_indices.npz", hashes["split_indices.npz"])
    train_ids, _ = load_split(split, cache["train_rows"])
    with np.load(split, allow_pickle=False) as data:
        if not np.array_equal(data["test_indices"], np.arange(cache["test_rows"])):
            raise ValueError("Test indices differ from official row order")
    clean_path = verified(args.features, "train_labels_clean.npy", hashes["train_labels_clean.npy"])
    test_labels_path = verified(args.features, "test_labels.npy", hashes["test_labels.npy"])
    test_features_path = verified(args.features, "test_features.npy", hashes["test_features.npy"])
    truth = label_array(load_npy(clean_path), cache["train_rows"], classes)[train_ids]
    noisy = label_array(load_npy(args.noisy_labels), len(train_ids), classes)
    soft_path = verified(args.correction, "purified_soft_labels.npy", output_hash["purified_soft_labels.npy"])
    soft = load_npy(soft_path)
    if (soft.shape != (len(train_ids), classes) or not np.isfinite(soft).all() or (soft < 0).any()
            or not np.allclose(soft.sum(1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Invalid soft labels")
    predicted = soft.argmax(axis=1)
    wrong_before = noisy != truth
    wrong_after = predicted != truth
    corrected = int((wrong_before & ~wrong_after).sum())
    corrupted = int((~wrong_before & wrong_after).sum())
    before_matrix = confusion(truth, noisy, classes)
    after_matrix = confusion(truth, predicted, classes)

    stages = verified(args.correction, "stage_predictions.npz", output_hash["stage_predictions.npz"])
    with np.load(stages, allow_pickle=False) as data:
        if not np.array_equal(data["train_indices"], train_ids):
            raise ValueError("Stage prediction indices differ from evaluation indices")
        keys = ("ipc", "eac", "state")
        labels = {key: data[key] for key in keys}
        expected = (run["config"]["epochs"], len(train_ids))
        if any(value.shape != expected or value.dtype.kind not in "iu"
               or np.any(value < 0) or np.any(value >= classes)
               for value in labels.values()):
            raise ValueError("Invalid stage label predictions")
        stage_metrics = [
            {"epoch": epoch + 1, **{
                key + "_pct": float(100 * (labels[key][epoch] == truth).mean()) for key in keys
            }}
            for epoch in range(expected[0])
        ]

    test_labels = label_array(load_npy(test_labels_path), cache["test_rows"], classes)
    test_features = load_npy(test_features_path, mmap_mode="r")
    if test_features.shape != (cache["test_rows"], cache["feature_dim"]):
        raise ValueError("Unexpected test feature shape")
    classifier = verified(args.correction, "eac_classifier.pt", output_hash["eac_classifier.pt"])
    test_pred = test_predictions(test_features, classifier, torch.device(args.device), args.batch_size)
    test_matrix = confusion(test_labels, test_pred, classes)
    row_entropy = -(soft * np.log(np.maximum(soft, 1e-12))).sum(axis=1)
    marginal = soft.mean(axis=0)
    marginal_entropy = float(-(marginal * np.log(np.maximum(marginal, 1e-12))).sum())
    per_class = []
    for c in range(classes):
        count = int(after_matrix[c].sum())
        per_class.append({"class_id": c, "train_samples": count,
                          "initial_label_accuracy_pct": percentage(before_matrix[c, c], count),
                          "purified_label_accuracy_pct": percentage(after_matrix[c, c], count),
                          "eac_test_accuracy_pct": percentage(test_matrix[c, c], test_matrix[c].sum())})
    summary = {
        "train_samples": len(truth), "test_samples": len(test_labels),
        "initial_label_accuracy_pct": percentage((~wrong_before).sum(), len(truth)),
        "purified_label_accuracy_pct": percentage((~wrong_after).sum(), len(truth)),
        "wrong_before": int(wrong_before.sum()), "wrong_after": int(wrong_after.sum()),
        "wrong_to_correct": corrected, "correct_to_wrong": corrupted,
        "correction_rate_pct": percentage(corrected, wrong_before.sum()),
        "miscorrection_rate_pct": percentage(corrupted, (~wrong_before).sum()),
        "eac_test_accuracy_pct": percentage((test_pred == test_labels).sum(), len(test_labels)),
        "mean_sample_entropy_nats": float(row_entropy.mean()),
        "marginal_class_entropy_nats": marginal_entropy, "per_class": per_class,
        "stage_accuracy": stage_metrics,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "metrics.json", summary)
    np.savez_compressed(args.output / "confusion_matrices.npz", train_before=before_matrix,
                        train_after=after_matrix, eac_test=test_matrix)
    shutil.copyfile(soft_path, args.output / "purified_soft_labels.npy")
    print({k: v for k, v in summary.items() if k not in ("per_class", "stage_accuracy")}, flush=True)


if __name__ == "__main__":
    main()

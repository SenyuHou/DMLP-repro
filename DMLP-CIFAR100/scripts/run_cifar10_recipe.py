"""Run the CIFAR-10 DMLP recipe on existing CIFAR-100 features and noisy labels."""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from _common import (
    PROJECT, config_record, configured_parser, label_array, load_npy,
    read_json, verified, write_json,
)
from run_dmlp_correction import prepare_inputs

# Import the exact training path used by the successful CIFAR-10 runner.
sys.path.insert(0, str(PROJECT.parent))
from run_purifier import (  # noqa: E402
    Branch, accuracy, feature_tensor, label_transitions, prepare_ipc_batches,
    seed_everything, train_recipe,
)


NOISE_LEVELS = (20, 50, 80, 90)


def ipc_batch_rows(train_size, ipc_batch, eac_batch, feature_dim):
    if train_size % eac_batch or ipc_batch % eac_batch:
        raise ValueError("Training size and IPC batch size must be multiples of the EAC batch size")
    sizes = [min(ipc_batch, train_size - start) for start in range(0, train_size, ipc_batch)]
    if len(sizes) > 1 and sizes[-1] < feature_dim:
        # The recipe inverts a D x D Gram matrix. Balance the last two IPC
        # batches if a short tail cannot span D dimensions on its own.
        total = sizes[-2] + sizes[-1]
        sizes[-2] = (total // (2 * eac_batch)) * eac_batch
        sizes[-1] = total - sizes[-2]
    if min(sizes) < feature_dim:
        raise ValueError("Each IPC batch must have at least as many rows as feature dimensions")
    ends = np.cumsum([0, *sizes]).tolist()
    return [slice(start, stop) for start, stop in zip(ends, ends[1:])]


@torch.no_grad()
def evaluate_test(args, cache, branches):
    # Match CIFAR-10: evaluate the two frozen CPU heads only after saving them.
    hashes = cache["sha256"]
    with np.load(args.features / "split_indices.npz", allow_pickle=False) as indices:
        if not np.array_equal(indices["test_indices"], np.arange(args.test_size)):
            raise ValueError("Test indices differ from cached test feature order")
    features = load_npy(verified(args.features, "test_features.npy", hashes["test_features.npy"]),
                        mmap_mode="r")
    if features.shape != (args.test_size, args.feature_dim) or features.dtype != np.float32:
        raise ValueError("Unexpected test feature shape or dtype")
    labels = label_array(load_npy(verified(args.features, "test_labels.npy", hashes["test_labels.npy"])),
                         args.test_size, args.classes)
    classifiers = [branch.linear.eval() for branch in branches]
    counts = np.zeros(args.classes, dtype=np.int64)
    correct = 0
    for start in range(0, len(features), args.eac_batch):
        rows = slice(start, start + args.eac_batch)
        x = feature_tensor(features[rows])
        pred = ((classifiers[0](x) + classifiers[1](x)) / 2).argmax(1).numpy()
        correct += int(np.count_nonzero(pred == labels[rows]))
        counts += np.bincount(pred, minlength=args.classes)
    return {
        "test_samples": len(labels),
        "eac_final_test_accuracy_pct": 100 * correct / len(labels),
        "eac_test_predicted_class_counts": counts.tolist(),
    }


def correct(args, rows):
    seed_everything(args.seed)
    (features, train_ids, meta_ids, noisy_values, meta_values, cache,
     manifest_hash, noisy_hash) = prepare_inputs(args)
    if (len(train_ids), len(meta_ids), cache["test_rows"], features.shape[1], cache["classes"]) != (
        args.train_size, args.meta_size, args.test_size, args.feature_dim, args.classes
    ):
        raise ValueError("Feature cache or split does not match the recipe configuration")
    device = torch.device(args.device)
    train = feature_tensor(features, train_ids)
    val = feature_tensor(features, meta_ids).to(device)
    noisy = torch.from_numpy(noisy_values).to(device)
    meta = torch.from_numpy(meta_values).to(device)
    meta_one_hot = F.one_hot(meta, args.classes).float()
    prior = torch.full((args.classes,), 1 / args.classes, device=device)
    branches = [Branch(args.feature_dim, noisy, device, classes=args.classes) for _ in range(2)]
    batch_sizes = [part.stop - part.start for part in rows]
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "arguments.json", {
        **config_record(args), "argv": [sys.executable, *sys.argv],
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "ipc_batch_sizes": batch_sizes, "cache_manifest_sha256": manifest_hash,
        "noisy_labels_sha256": noisy_hash,
    })

    # Training truth is used only for the same offline accuracy logging as CIFAR-10.
    clean_path = verified(args.features, "train_labels_clean.npy", cache["sha256"]["train_labels_clean.npy"])
    truth_values = label_array(load_npy(clean_path), cache["train_rows"], args.classes)[train_ids]
    truth = torch.from_numpy(truth_values).to(device)
    batches, fit_devices = prepare_ipc_batches(
        train, args.ipc_batch, device, args.ipc_fit_device, batch_rows=rows
    )
    print(f"noise={args.noise}% train={len(train_ids)} meta={len(meta_ids)} epochs={args.epochs} "
          f"ipc_batch_sizes={batch_sizes} ipc_fit_devices={fit_devices} training_device={device}",
          flush=True)
    with (args.output / "training_metrics.jsonl").open("w", encoding="utf-8") as epoch_log:
        soft, final, row_sum_error, raw_sum_error = train_recipe(
            branches, batches, val, meta, meta_one_hot, prior, truth,
            args.epochs, args.eac_batch, args.eac_period, epoch_log=epoch_log,
        )

    purified = soft.argmax(1)
    truth = truth.cpu()
    noisy = noisy.cpu()
    np.savez_compressed(args.output / "purified_labels.npz", soft_labels=soft.numpy(),
                        train_indices=train_ids, meta_indices=meta_ids, noisy_labels=noisy.numpy(),
                        purified_labels=purified.numpy(), clean_labels=truth.numpy())
    torch.save({"eac": [branch.linear.cpu().state_dict() for branch in branches],
                "feature_dim": args.feature_dim, "classes": args.classes},
               args.output / "eac_weights.pt")

    changed = noisy != truth
    summary = {
        "train_shape": list(soft.shape),
        "meta_size": len(meta_ids),
        "initial_label_accuracy_pct": accuracy(F.one_hot(noisy, args.classes), truth),
        "ipc_pre_exchange_accuracy_pct": np.average(
            [batch["ipc_accuracy_pct"] for batch in final], axis=0, weights=batch_sizes
        ).tolist(),
        "purified_label_accuracy_pct": accuracy(soft, truth),
        "purified_accuracy_on_corrupted_pct": accuracy(soft[changed], truth[changed]),
        "purified_accuracy_on_initially_clean_pct": accuracy(soft[~changed], truth[~changed]),
        "label_transitions": label_transitions(noisy, purified, truth),
        "purified_predicted_class_counts": torch.bincount(purified, minlength=args.classes).tolist(),
        "ipc_fit_devices": fit_devices,
        "exchange_epoch": args.epochs,
        "exchange_samples": int(sum(batch_sizes)),
        "min_probability": soft.min().item(),
        "max_probability": soft.max().item(),
        "max_row_sum_error": row_sum_error,
        "raw_max_row_sum_error": raw_sum_error,
        **evaluate_test(args, cache, branches),
    }
    write_json(args.output / "metrics.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


def main():
    parser = configured_parser(__doc__, "cifar10_recipe.yaml")
    parser.add_argument("--features", type=Path, default=PROJECT / "features/cifar100")
    parser.add_argument("--noise-root", type=Path, default=PROJECT / "noisy_labels/cifar100")
    parser.add_argument("--results-root", type=Path, default=PROJECT / "results/cifar100-cifar10-recipe")
    parser.add_argument("--noise", nargs="+", type=int, choices=NOISE_LEVELS, default=NOISE_LEVELS)
    parser.add_argument("--epochs", type=int, help="override each selected noise level's epoch count")
    args = parser.parse_args()
    if (args.classes, args.feature_dim, args.train_size, args.meta_size, args.test_size) != (
        100, 2048, 49000, 1000, 10000
    ):
        parser.error("This entry point requires the existing 2,048-dimensional CIFAR-100 split")
    if (min(args.ipc_batch, args.eac_batch, args.eac_period) < 1 or args.seed < 0
            or args.ipc_fit_device not in ("cpu", "auto") or len(set(args.noise)) != len(args.noise)):
        parser.error("Invalid batch size, exchange period, seed, IPC fit device or duplicate noise level")
    try:
        rows = ipc_batch_rows(args.train_size, args.ipc_batch, args.eac_batch, args.feature_dim)
    except ValueError as exc:
        parser.error(str(exc))

    tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    runs = []
    for pct in args.noise:
        setting = f"symmetric_{pct}"
        epochs = getattr(args, f"epochs_sym{pct}") if args.epochs is None else args.epochs
        if epochs < 2 or (epochs - 1) % args.eac_period:
            parser.error(f"{pct}%: the nonzero final epoch index must be divisible by --eac-period")
        noise_dir = args.noise_root / f"{setting}_seed0"
        labels = noise_dir / "noisy_train_labels.npy"
        metadata_path = noise_dir / "noise_metadata.json"
        if not labels.is_file() or not metadata_path.is_file():
            parser.error(f"Missing existing noise cache: {noise_dir}")
        metadata = read_json(metadata_path)
        if (metadata["mode"], metadata["requested_rate"], metadata["seed"]) != ("symmetric", pct / 100, 0):
            parser.error(f"Unexpected noise settings in {metadata_path}")
        run_args = type(args)(**{
            **vars(args), "noise": pct, "epochs": epochs, "noisy_labels": labels,
            "output": args.results_root / setting / tag,
        })
        runs.append(run_args)

    for run_args in runs:
        correct(run_args, rows)


if __name__ == "__main__":
    main()

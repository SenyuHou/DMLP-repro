"""CIFAR-10 reproduction runner for the public DMLP.py algorithm."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import CIFAR10
from tqdm import tqdm


CLASSES = 10
META_SIZE = 1000
FEATURED_TRAIN_ROWS = 49000
CIFAR_TRAIN_ROWS = 50000


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-cifar10", action="store_true",
                        help="use all local CIFAR-10 training images and generate synthetic noise")
    parser.add_argument("--features", type=Path,
                        help="directory of the author arrays or an aligned full trainfeatures.npy")
    parser.add_argument("--ssl-epochs", type=int, default=20)
    parser.add_argument("--ssl-batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--ipc-batch", type=int, default=7000)
    parser.add_argument("--ipc-fit-device", choices=("auto", "cpu"), default="auto",
                        help="device for the IPC factor; auto retries cuSOLVER handle failures on CPU")
    parser.add_argument("--eac-batch", type=int, default=500)
    parser.add_argument("--epochs", type=int, default=21)
    parser.add_argument("--eac-period", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.full_cifar10:
        if args.train_size not in (None, CIFAR_TRAIN_ROWS - META_SIZE):
            parser.error("--full-cifar10 uses all 49,000 training rows after the meta split")
        args.train_size = CIFAR_TRAIN_ROWS - META_SIZE
        if args.ssl_epochs < 1 or not 2 <= args.ssl_batch <= CIFAR_TRAIN_ROWS or args.workers < 0:
            parser.error("invalid SimCLR epochs, batch size or worker count")
    else:
        if args.features is None:
            parser.error("--features is required without --full-cifar10")
        if args.train_size is None:
            args.train_size = 14000
        if not 0 < args.train_size <= FEATURED_TRAIN_ROWS - META_SIZE:
            parser.error("train size must be in [1, 48000] for the published feature files")
    if min(args.ipc_batch, args.eac_batch, args.eac_period, args.epochs) < 1:
        parser.error("batch sizes, period and epochs must be positive")
    if args.train_size % args.ipc_batch or args.ipc_batch % args.eac_batch:
        parser.error("train size and batch sizes must yield complete author-style batches")
    if args.epochs < 2 or (args.epochs - 1) % args.eac_period:
        parser.error("the public code runs EAC exchange only on a nonzero final index divisible by the period")
    return args


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_array(root, name, rows, features=False):
    array = np.load(root / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    if features:
        if array.ndim != 2 or array.shape[0] != rows or array.dtype.kind != "f":
            raise ValueError(f"{name} must be a floating-point matrix with {rows} rows")
    elif array.shape != (rows,) or array.dtype.kind not in "fiu" or (
        not np.isfinite(array).all() or (array != np.floor(array)).any()
        or (array < 0).any() or (array >= CLASSES).any()
    ):
        raise ValueError(f"{name} must contain {rows} integer CIFAR-10 labels")
    return array


def feature_tensor(array, indices=None):
    values = array if indices is None else array[indices]
    tensor = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
    if not torch.isfinite(tensor).all():
        raise ValueError("Features contain NaN or Inf")
    return tensor


class Branch:
    def __init__(self, dim, noisy, device, classes=CLASSES):
        self.labels = F.one_hot(noisy, classes).float().requires_grad_()
        self.ipc_optimizer = torch.optim.Adam(
            [self.labels], 0.01, betas=(0.5, 0.999), weight_decay=3e-4
        )
        self.linear = nn.Sequential(nn.Linear(dim, classes), nn.Softmax(dim=1)).to(device)
        self.eac_optimizer = torch.optim.Adam(
            self.linear.parameters(), 0.03, betas=(0.5, 0.999), weight_decay=3e-4
        )

    def ipc(self, features, batch, fit, val_features, val_labels, val_one_hot, prior):
        self.ipc_optimizer.zero_grad()
        weights = fit @ self.labels[batch]
        val_pred = val_features @ weights
        loss = F.cross_entropy(val_pred, val_labels) + F.mse_loss(
            val_pred, val_one_hot, reduction="sum"
        )
        predicted_mean = (features @ weights).softmax(dim=1).mean(dim=0)
        loss = loss + (prior * (prior / predicted_mean).log()).sum()
        loss.backward()
        self.ipc_optimizer.step()
        return loss.item()

    def eac(self, epoch, features, batch, size, prior):
        self.eac_optimizer.param_groups[0]["lr"] = 0.006 if epoch <= 3 else 0.0006
        targets = self.labels[batch].detach().argmax(dim=1)
        total = 0.0
        for start in range(0, len(features), size):
            part = slice(start, start + size)
            self.eac_optimizer.zero_grad()
            predicted = self.linear(features[part])
            loss = F.cross_entropy(predicted, targets[part])
            predicted = predicted.softmax(dim=1)
            confidence = (predicted.log() * predicted).sum(dim=1).mean()
            mean = predicted.softmax(dim=1).mean(dim=0)
            balance = (prior * (prior / mean).log()).sum()
            loss = loss + 2200 * balance + 0.4 * confidence
            loss.backward()
            self.eac_optimizer.step()
            total += loss.item()
        return total / (len(features) // size)


def accuracy(prediction, target):
    return 100 * (prediction.argmax(dim=1) == target).float().mean().item()


def symmetric_noise(clean, train_ids, seed):
    """Flip exactly 20% of the noisy training subset, leaving meta labels clean."""
    rng = np.random.default_rng(seed)
    noisy = clean.copy()
    flipped = rng.choice(train_ids, size=len(train_ids) // 5, replace=False)
    noisy[flipped] = (clean[flipped] + rng.integers(1, CLASSES, size=len(flipped))) % CLASSES
    return noisy


def label_transitions(noisy, purified, truth):
    before_wrong = noisy != truth
    after_wrong = purified != truth
    wrong_before = int(before_wrong.sum())
    wrong_after = int(after_wrong.sum())
    corrected = int((before_wrong & ~after_wrong).sum())
    corrupted = int((~before_wrong & after_wrong).sum())
    return {
        "samples": len(truth),
        "wrong_before": wrong_before,
        "wrong_after": wrong_after,
        "noise_before_pct": 100 * wrong_before / len(truth),
        "noise_after_pct": 100 * wrong_after / len(truth),
        "noise_reduction_pp": 100 * (wrong_before - wrong_after) / len(truth),
        "net_corrected": corrected - corrupted,
        "wrong_to_correct": corrected,
        "correct_to_wrong": corrupted,
        "wrong_to_wrong": wrong_before - corrected,
        "correct_to_correct": len(truth) - wrong_before - corrupted,
        "wrong_to_different_wrong": int((before_wrong & after_wrong & (noisy != purified)).sum()),
    }


def ipc_factor(features):
    xt = features.transpose(0, 1)
    return torch.inverse(xt @ features) @ xt


def prepare_ipc_batches(train, batch_size, device, mode, batch_rows=None):
    # The factors only depend on frozen features and are reused across epochs.
    fit_device = torch.device("cpu") if mode == "cpu" else device
    fit_devices = set()
    batches = []
    if batch_rows is None:
        batch_rows = (slice(start, start + batch_size)
                      for start in range(0, len(train), batch_size))
    for rows in batch_rows:
        host_features = train[rows]
        batch_features = host_features.to(device)
        features_for_fit = host_features if fit_device.type == "cpu" else batch_features
        try:
            fit = ipc_factor(features_for_fit)
        except RuntimeError as exc:
            if fit_device.type != "cuda" or "cusolverdncreate" not in str(exc).lower():
                raise
            print(f"IPC factor: cuSOLVER handle creation failed on {fit_device}; "
                  "using CPU for this and subsequent batches.", flush=True)
            fit_device = torch.device("cpu")
            fit = ipc_factor(host_features)
        if not torch.isfinite(fit).all():
            raise ValueError(f"Nonfinite IPC least-squares factor in rows {rows}")
        fit_devices.add(str(fit_device))
        batches.append((rows, batch_features, fit.to(device)))
    return batches, sorted(fit_devices)


def train_recipe(branches, batches, val, meta_labels, meta_one_hot, prior, truth,
                 epochs, eac_batch, eac_period, epoch_log=None):
    """Run the shared two-branch IPC/EAC loop and export terminal exchange snapshots."""
    classes = prior.numel()
    exported = []
    with tqdm(total=epochs * len(batches), desc="IPC/EAC", unit="batch",
              dynamic_ncols=True, disable=None) as progress:
        for epoch in range(epochs):
            progress.set_postfix_str(f"epoch {epoch + 1}/{epochs}", refresh=False)
            metrics = []
            exchange = epoch != 0 and epoch % eac_period == 0 and epoch == epochs - 1
            for rows, x, fit in batches:
                before = [branch.labels[rows].detach().clone() for branch in branches]
                ipc = [
                    branch.ipc(x, rows, fit, val, meta_labels, meta_one_hot, prior)
                    for branch in branches
                ]
                ipc_after = [branch.labels[rows].detach().clone() for branch in branches]
                old_params = [branch.linear[0].weight.detach().clone() for branch in branches]
                eac = [branch.eac(epoch, x, rows, eac_batch, prior) for branch in branches]
                with torch.no_grad():
                    predictions = [branch.linear(x) for branch in branches]
                    if exchange:
                        # Author terminal cross-branch exchange, the eta_E=1 case of Eq. 9.
                        branches[0].labels[rows].copy_(predictions[1])
                        branches[1].labels[rows].copy_(predictions[0])
                        # Later IPC batches can still move these rows through dense Adam
                        # momentum. Snapshot the exchanged distributions at this point.
                        exported.append(
                            (branches[0].labels[rows].cpu().double()
                             + branches[1].labels[rows].cpu().double()) / 2
                        )
                    metrics.append({
                        "ipc_loss": ipc,
                        "eac_loss": eac,
                        "ipc_mean_abs_delta": [(new - old).abs().mean().item()
                                               for old, new in zip(before, ipc_after)],
                        "ipc_accuracy_pct": [accuracy(scores, truth[rows]) for scores in ipc_after],
                        "eac_weight_mean_abs_delta": [
                            (branch.linear[0].weight - old).abs().mean().item()
                            for branch, old in zip(branches, old_params)
                        ],
                        "eac_accuracy_pct": accuracy((predictions[0] + predictions[1]) / 2, truth[rows]),
                        "exchange_mean_abs_delta": [
                            (branch.labels[rows] - old).abs().mean().item()
                            for branch, old in zip(branches, ipc_after)
                        ] if exchange else [],
                    })
                progress.update()
            # True labels above are used only for offline diagnostics.
            with tqdm.external_write_mode(file=sys.stdout):
                record = json.dumps({"epoch": epoch + 1, "exchange": exchange, "batches": metrics},
                                    allow_nan=False)
                print(record, flush=True)
                if epoch_log is not None:
                    epoch_log.write(record + "\n")
                    epoch_log.flush()

    with torch.no_grad():
        soft = torch.cat(exported, dim=0)
        row_sums = soft.sum(dim=1, keepdim=True)
        raw_sum_error = (row_sums - 1).abs().max().item()
        print(f"raw_soft_min={soft.min().item():.10g} raw_soft_max={soft.max().item():.10g} "
              f"raw_max_row_sum_error={raw_sum_error:.10g}", flush=True)
        if (soft.shape != (len(truth), classes) or not torch.isfinite(soft).all()
                or soft.min() < 0 or raw_sum_error > 1e-6):
            raise ValueError("EAC returned invalid probability rows before export")
        # Remove CUDA softmax rounding at export; leave all training tensors intact.
        soft = (soft / row_sums).float()
        row_sum_error = (soft.sum(dim=1) - 1).abs().max().item()
        if soft.max() > 1 or row_sum_error > 1e-6:
            raise ValueError("Purified labels must be a row-normalized probability matrix")
        if not all(
            all(delta > 0 for delta in batch[key])
            for batch in metrics
            for key in ("ipc_mean_abs_delta", "eac_weight_mean_abs_delta", "exchange_mean_abs_delta")
        ):
            raise ValueError("Expected IPC, EAC classifier and terminal exchange changes")
    return soft, metrics, row_sum_error, raw_sum_error


def run(args):
    seed_everything(args.seed)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "arguments.json", {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "argv": [sys.executable, *sys.argv],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    })
    names = ("trainfeatures", "correctlabels", "trainlabels", "testfeatures", "testlabels")
    usable_rows = CIFAR_TRAIN_ROWS if args.full_cifar10 else FEATURED_TRAIN_ROWS
    order = torch.randperm(usable_rows, generator=torch.Generator().manual_seed(args.seed)).numpy()
    meta_ids = order[-META_SIZE:]
    train_ids = order[:args.train_size]
    if np.intersect1d(meta_ids, train_ids).size:
        raise ValueError("Training and meta indices overlap")

    local = CIFAR10(args.data_root, train=True, download=False)
    if args.full_cifar10:
        clean = np.asarray(local.targets, dtype=np.int64)
        if args.features is None:
            from cifar_simclr import extract_features

            feature_root = args.output
            extract_features(local.data, args, feature_root / "trainfeatures.npy")
            seed_everything(args.seed)
        else:
            feature_root = args.features
        features = load_array(feature_root, names[0], CIFAR_TRAIN_ROWS, features=True)
        if np.any(~np.any(features, axis=1)):
            raise ValueError("Full CIFAR-10 features must have no all-zero rows")
        source_noise = symmetric_noise(clean, train_ids, args.seed)
        input_paths = [feature_root / "trainfeatures.npy"]
    else:
        features = load_array(args.features, names[0], CIFAR_TRAIN_ROWS, features=True)
        clean = load_array(args.features, names[1], CIFAR_TRAIN_ROWS)
        source_noise = load_array(args.features, names[2], CIFAR_TRAIN_ROWS)
        if not np.array_equal(clean[:usable_rows], local.targets[:usable_rows]):
            raise ValueError("Author clean-label sequence differs from local CIFAR-10 train order")
        # Published symmetric80 includes noisy labels for the padded feature rows.
        # Those rows are outside the index pool and are never used.
        if np.any(clean[usable_rows:]) or np.any(features[usable_rows:]):
            raise ValueError("Expected zero padding in the last 1,000 feature and clean-label rows")
        input_paths = [args.features / (name + ".npy") for name in names]
    del local
    train = feature_tensor(features, train_ids)
    val = feature_tensor(features, meta_ids).to(device)
    if args.ipc_batch < train.shape[1]:
        raise ValueError("IPC batch must have at least as many rows as feature dimensions")
    noisy = torch.from_numpy(source_noise[train_ids].astype(np.int64)).to(device)
    truth = torch.from_numpy(clean[train_ids].astype(np.int64)).to(device)
    meta_labels = torch.from_numpy(clean[meta_ids].astype(np.int64)).to(device)
    meta_one_hot = F.one_hot(meta_labels, CLASSES).float()
    prior = torch.full((CLASSES,), 1 / CLASSES, device=device)
    branches = [Branch(train.shape[1], noisy, device) for _ in range(2)]
    initial_accuracy = accuracy(F.one_hot(noisy, CLASSES), truth)
    source_noise_pct = 100 * np.mean(
        source_noise[:usable_rows] != clean[:usable_rows]
    )
    noise_source = "synthetic" if args.full_cifar10 else "official"
    print(f"features={features.shape} train={len(train_ids)} meta={len(meta_ids)} "
          f"usable_rows={usable_rows} padded_rows={len(features) - usable_rows} "
          f"{noise_source}_pool_noise={source_noise_pct:.4f}% "
          f"selected_noise={100 - initial_accuracy:.4f}% device={device}", flush=True)
    print(f"meta_class_counts={meta_one_hot.sum(dim=0).tolist()}", flush=True)

    batches, fit_devices = prepare_ipc_batches(train, args.ipc_batch, device, args.ipc_fit_device)
    print(f"ipc_fit_devices={','.join(fit_devices)} training_device={device}", flush=True)

    soft, metrics, row_sum_error, raw_sum_error = train_recipe(
        branches, batches, val, meta_labels, meta_one_hot, prior, truth,
        args.epochs, args.eac_batch, args.eac_period,
    )

    with torch.no_grad():
        truth = truth.cpu()
        noisy = noisy.cpu()
        purified = soft.argmax(dim=1)
        transitions = label_transitions(noisy, purified, truth)
        np.savez_compressed(
            args.output / "purified_labels.npz", soft_labels=soft.numpy(),
            train_indices=train_ids, meta_indices=meta_ids, noisy_labels=noisy.numpy(),
            purified_labels=purified.numpy(), clean_labels=truth.numpy(),
        )
        torch.save({
            "eac": [branch.linear.cpu().state_dict() for branch in branches],
            "feature_dim": train.shape[1],
        }, args.output / "eac_weights.pt")

        changed = noisy != truth
        test_metrics = {}
        if not args.full_cifar10:
            # Load the test split only after freezing and saving the final model.
            test_features = feature_tensor(load_array(args.features, names[3], 10000, features=True))
            test_labels = load_array(args.features, names[4], 10000)
            test = CIFAR10(args.data_root, train=False, download=False)
            if not np.array_equal(test_labels, test.targets):
                raise ValueError("Author test-label sequence differs from local CIFAR-10 test order")
            if test_features.shape[1] != train.shape[1]:
                raise ValueError("Train and test feature dimensions differ")
            test_scores = sum(branch.linear.eval()(test_features) for branch in branches) / 2
            held_out = torch.from_numpy(test_labels.astype(np.int64))
            test_metrics["eac_final_test_accuracy_pct"] = accuracy(test_scores, held_out)
        summary = {
            "train_shape": list(soft.shape),
            "meta_size": len(meta_ids),
            "initial_label_accuracy_pct": initial_accuracy,
            "ipc_pre_exchange_accuracy_pct": [
                float(value) for value in np.mean([b["ipc_accuracy_pct"] for b in metrics], axis=0)
            ],
            "purified_label_accuracy_pct": accuracy(soft, truth.cpu()),
            "purified_accuracy_on_corrupted_pct": accuracy(soft[changed], truth.cpu()[changed]),
            "purified_accuracy_on_initially_clean_pct": accuracy(soft[~changed], truth.cpu()[~changed]),
            "label_transitions": transitions,
            "noise_source": noise_source,
            "input_pool_size": usable_rows,
            "ipc_fit_devices": fit_devices,
            "excluded_padded_rows": len(features) - usable_rows,
            **test_metrics,
            "min_probability": soft.min().item(),
            "max_probability": soft.max().item(),
            "max_row_sum_error": row_sum_error,
            "raw_max_row_sum_error": raw_sum_error,
            "exchange_epoch": args.epochs,
            "input_sha256": {
                path.name: sha256(path) for path in input_paths
            },
        }
    if not args.full_cifar10:
        summary["official_noise_pct"] = float(source_noise_pct)
    write_json(args.output / "metrics.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    run(parse_args())

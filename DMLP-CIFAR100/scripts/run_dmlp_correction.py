"""Correct noisy labels from one fixed feature cache with paper-style IPC/EAC."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm

from _common import (
    config_record, configured_parser, label_array, load_npy, load_split,
    read_json, set_seed, sha256, verified, write_json,
)


def ridge_validation_map(train_features, meta_features, ridge, fit_device, device):
    features = train_features.to(fit_device, dtype=torch.float64)
    transpose = features.T
    gram = transpose @ features
    gram.diagonal().add_(ridge)
    # Equivalent to F_meta @ (F_train.T @ F_train + ridge * I)^(-1) @ F_train.T.
    mapping = meta_features.to(fit_device, dtype=torch.float64) @ torch.linalg.solve(gram, transpose)
    if not torch.isfinite(mapping).all():
        raise ValueError("Nonfinite IPC validation map")
    return mapping.to(device, dtype=torch.float32)


def entropy(probabilities):
    return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=1).mean()


@torch.no_grad()
def ema_update(logits, prediction, alpha, eta):
    probability = (alpha * logits).softmax(dim=1).lerp(prediction, eta)
    # Store the updated distribution in the same softmax parameterization as IPC.
    logits.copy_(probability.clamp_min(1e-12).log() / alpha)


def prepare_inputs(args):
    manifest_file = args.features / "feature_metadata.json"
    cache = read_json(manifest_file)
    hashes = cache["sha256"]
    if cache["dataset"] != "cifar100" or args.classes != cache["classes"]:
        raise ValueError("Dataset or class count disagrees with the feature cache")
    manifest_hash = sha256(manifest_file)
    split_path = verified(args.features, "split_indices.npz", hashes["split_indices.npz"])
    train_ids, meta_ids = load_split(split_path, cache["train_rows"])
    noise = read_json(args.noisy_labels.parent / "noise_metadata.json")
    noisy_hash = sha256(args.noisy_labels)
    if (noise["cache_manifest_sha256"] != manifest_hash
            or noise["split_sha256"] != hashes["split_indices.npz"]
            or noise["labels_sha256"] != noisy_hash):
        raise ValueError("Noise labels do not belong to this exact feature cache and split")
    noisy = label_array(load_npy(args.noisy_labels), len(train_ids), args.classes)
    # No read access to clean training labels or test arrays in the correction stage.
    meta_path = verified(args.features, "meta_labels_clean.npy", hashes["meta_labels_clean.npy"])
    meta = label_array(load_npy(meta_path), len(meta_ids), args.classes)
    feature_path = verified(args.features, "train_features.npy", hashes["train_features.npy"])
    features = load_npy(feature_path, mmap_mode="r")
    if (features.shape != (cache["train_rows"], cache["feature_dim"])
            or features.dtype != np.float32 or not np.isfinite(features).all()):
        raise ValueError("Invalid cached training features")
    return features, train_ids, meta_ids, noisy, meta, cache, manifest_hash, noisy_hash


def run(args):
    set_seed(args.seed)
    (features, train_ids, meta_ids, noisy, meta, cache,
     manifest_hash, noisy_hash) = prepare_inputs(args)
    device = torch.device(args.device)
    fit_device = torch.device(args.fit_device)
    meta_features = torch.from_numpy(features[meta_ids])
    targets = F.one_hot(torch.from_numpy(meta).to(device), args.classes).float()
    classifier = nn.Linear(features.shape[1], args.classes).to(device)
    eac_optimizer = torch.optim.Adam(classifier.parameters(), lr=args.eac_lr)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "arguments.json", config_record(args))

    # Independent label parameters keep Adam momentum local to the current minibatch.
    groups = []
    starts = range(0, len(train_ids), args.ipc_batch_size)
    for start in tqdm(starts, desc="IPC ridge factors", disable=None):
        end = min(start + args.ipc_batch_size, len(train_ids))
        batch = torch.from_numpy(features[train_ids[start:end]])
        mapping = ridge_validation_map(batch, meta_features, args.ridge_lambda, fit_device, device)
        labels = torch.from_numpy(noisy[start:end]).to(device)
        logits = nn.Parameter(F.one_hot(labels, args.classes).float())
        optimizer = torch.optim.Adam([logits], lr=args.ipc_lr)
        groups.append((batch.to(device), mapping, logits, optimizer))

    ipc_history, eac_history, state_history = [], [], []
    update_history, history = [], []
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        ipc_predictions = []
        epoch_updates = 0
        ipc_loss_total = eac_loss_total = 0.0
        ipc_update_total = 0.0
        eac_minibatches = 0
        with tqdm(groups, desc=f"IPC/EAC {epoch}/{args.epochs}", leave=False, disable=None) as progress:
            for batch, mapping, logits, optimizer in progress:
                optimizer.zero_grad()
                label_dist = (args.alpha * logits).softmax(dim=1)
                val_prediction = mapping @ label_dist
                ipc_loss = ((val_prediction - targets).square().sum(dim=1).mean()
                            + args.ipc_entropy_weight * entropy(val_prediction.softmax(dim=1)))
                ipc_loss.backward()
                optimizer.step()
                ipc_loss_total += ipc_loss.item()
                with torch.no_grad():
                    updated_dist = (args.alpha * logits).softmax(dim=1)
                    ipc_update_total += (updated_dist - label_dist).abs().sum().item()
                ipc_labels = logits.detach().argmax(dim=1)
                ipc_predictions.append(ipc_labels.cpu().numpy().astype(np.int16))

                for image_features, training_labels in zip(batch.split(args.eac_batch_size),
                                                            ipc_labels.split(args.eac_batch_size)):
                    eac_optimizer.zero_grad()
                    pred = classifier(image_features)
                    loss = (F.cross_entropy(pred, training_labels)
                            + args.eac_entropy_weight * entropy(pred.softmax(dim=1)))
                    loss.backward()
                    eac_optimizer.step()
                    eac_loss_total += loss.item()
                    eac_minibatches += 1

                global_step += 1
                if args.eac_period_unit == "batch" and global_step % args.eac_period == 0:
                    with torch.no_grad():
                        ema_update(logits, classifier(batch).softmax(dim=1), args.alpha, args.eta_e)
                    epoch_updates += 1
                    update_history.append({"epoch": epoch, "ipc_step": global_step, "samples": len(batch)})

        with torch.no_grad():
            eac_predictions = []
            update_all = args.eac_period_unit == "epoch" and epoch % args.eac_period == 0
            for batch, _, logits, _ in groups:
                prediction = classifier(batch).softmax(dim=1)
                eac_predictions.append(prediction.argmax(dim=1).cpu().numpy().astype(np.int16))
                if update_all:
                    ema_update(logits, prediction, args.alpha, args.eta_e)
            if update_all:
                epoch_updates += 1
                update_history.append({"epoch": epoch, "ipc_step": global_step, "samples": len(train_ids)})
        ipc_history.append(np.concatenate(ipc_predictions))
        eac_history.append(np.concatenate(eac_predictions))
        state_history.append(np.concatenate([
            logits.detach().argmax(dim=1).cpu().numpy().astype(np.int16)
            for _, _, logits, _ in groups
        ]))
        entry = {
            "epoch": epoch, "ipc_loss": ipc_loss_total / len(groups),
            "eac_loss": eac_loss_total / eac_minibatches, "eac_updates": epoch_updates,
            "ipc_mean_abs_probability_update": ipc_update_total / (len(train_ids) * args.classes),
        }
        history.append(entry)
        print(entry, flush=True)

    with torch.no_grad():
        soft = torch.cat([(args.alpha * group[2]).softmax(dim=1).cpu() for group in groups]).numpy()
    if (not np.isfinite(soft).all() or np.any(soft < 0)
            or not np.allclose(soft.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Final labels must be finite probability rows")
    np.save(args.output / "purified_soft_labels.npy", soft)
    np.savez_compressed(args.output / "stage_predictions.npz", train_indices=train_ids,
                        ipc=np.stack(ipc_history), eac=np.stack(eac_history), state=np.stack(state_history))
    torch.save({"weight": classifier.weight.detach().cpu(), "bias": classifier.bias.detach().cpu()},
               args.output / "eac_classifier.pt")
    write_json(args.output / "training_metrics.json", history)
    write_json(args.output / "correction_metadata.json", {
        "config": config_record(args), "cache_manifest_sha256": manifest_hash,
        "cache_sha256": cache["sha256"], "noisy_labels_sha256": noisy_hash,
        "train_samples": len(train_ids), "meta_samples": len(meta_ids),
        "global_ipc_steps": global_step, "eac_updates": update_history,
        "output_sha256": {file.name: sha256(file) for file in sorted(args.output.iterdir())},
    })


def main():
    parser = configured_parser(__doc__, "dmlp_cifar100.yaml")
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--noisy-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.classes < 2 or min(args.epochs, args.ipc_batch_size, args.eac_batch_size,
                                args.eac_period) < 1
            or min(args.ridge_lambda, args.ipc_lr, args.eac_lr, args.alpha) <= 0
            or min(args.ipc_entropy_weight, args.eac_entropy_weight) < 0
            or not 0 < args.eta_e <= 1 or args.seed < 0
            or args.eac_period_unit not in ("batch", "epoch")):
        parser.error("Invalid DMLP configuration")
    steps = args.epochs
    if args.eac_period_unit == "batch":
        cache = read_json(args.features / "feature_metadata.json")
        rows = cache["train_rows"] - cache["meta_size"]
        steps *= (rows + args.ipc_batch_size - 1) // args.ipc_batch_size
    if steps < args.eac_period:
        parser.error("Training budget must cover at least one EAC label update")
    run(args)


if __name__ == "__main__":
    main()

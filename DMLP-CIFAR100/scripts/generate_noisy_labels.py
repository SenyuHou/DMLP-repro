"""Generate symmetric noisy labels in the frozen training-split order."""

import argparse
from pathlib import Path

import numpy as np

from _common import label_array, load_npy, load_split, read_json, sha256, verified, write_json


def symmetric(clean, classes, rate, rng):
    noisy = clean.copy()
    # Each chosen label becomes a uniformly drawn different class.
    count = int(np.floor(len(clean) * rate + 0.5))
    selected = rng.choice(len(clean), size=count, replace=False)
    noisy[selected] = (clean[selected] + rng.integers(1, classes, size=count)) % classes
    return noisy


NOISE_MODES = {"symmetric": symmetric}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory for this noise setting")
    parser.add_argument("--mode", choices=NOISE_MODES, default="symmetric")
    parser.add_argument("--rate", type=float, required=True, help="fraction in the interval [0, 1]")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.rate <= 1 or args.seed < 0:
        parser.error("Invalid noise rate or seed")

    manifest_file = args.features / "feature_metadata.json"
    cache = read_json(manifest_file)
    hashes = cache["sha256"]
    split = verified(args.features, "split_indices.npz", hashes["split_indices.npz"])
    train, _ = load_split(split, cache["train_rows"])
    clean_path = verified(args.features, "train_labels_clean.npy", hashes["train_labels_clean.npy"])
    clean = label_array(load_npy(clean_path), cache["train_rows"], cache["classes"])[train]
    noisy = NOISE_MODES[args.mode](clean, cache["classes"], args.rate, np.random.default_rng(args.seed))
    changed = int(np.count_nonzero(noisy != clean))
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output / "noisy_train_labels.npy"
    np.save(out, noisy)
    write_json(args.output / "noise_metadata.json", {
        "mode": args.mode, "requested_rate": args.rate, "actual_rate": changed / len(noisy),
        "changed": changed, "train_samples": len(noisy), "seed": args.seed,
        "label_order": "train_indices in split_indices.npz",
        "cache_manifest_sha256": sha256(manifest_file), "split_sha256": hashes["split_indices.npz"],
        "labels_sha256": sha256(out),
    })
    print(f"{changed}/{len(noisy)} labels changed. Saved {out}", flush=True)


if __name__ == "__main__":
    main()

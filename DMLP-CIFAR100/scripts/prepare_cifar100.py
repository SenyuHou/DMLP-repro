"""Prepare the shared CIFAR-100 feature cache from a local dataset."""

import argparse
from pathlib import Path

from _common import PROJECT, read_json, run_script, sha256, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--features", type=Path, default=PROJECT / "features/cifar100")
    parser.add_argument("--checkpoint", type=Path, help="use a trusted local checkpoint directly")
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=PROJECT / "checkpoints/simclr_cifar100/run0")
    parser.add_argument("--simclr-config", type=Path, default=PROJECT / "configs/simclr_cifar100.yaml")
    parser.add_argument("--test-limit", type=int, default=10000, help="limit only for a smoke cache")
    parser.add_argument("--no-test-monitor", action="store_true",
                        help="record meta-validation kNN only during any new pretraining")
    args = parser.parse_args()

    if args.features.exists():
        manifest = args.features / "feature_metadata.json"
        if not manifest.is_file():
            parser.error(f"Incomplete feature cache: {args.features}. Choose a new --features path.")
        metadata = read_json(manifest)
        if metadata["dataset"] != "cifar100" or metadata["test_rows"] != args.test_limit:
            parser.error("Feature cache does not match the requested dataset or test size")
        if args.checkpoint is not None and sha256(args.checkpoint) != metadata["checkpoint_sha256"]:
            parser.error("Existing cache uses a different checkpoint. Choose a new --features path.")
        for name, expected in metadata["sha256"].items():
            verified(args.features, name, expected)
        print(f"Reusing feature cache: {args.features.resolve()}", flush=True)
        return

    weights = args.checkpoint
    if weights is None:
        official = PROJECT / "checkpoints/simclr_cifar100/official.pt"
        final = args.checkpoint_dir / "final.pt"
        if official.is_file() or not final.is_file():
            monitor_options = ["--no-test-monitor"] if args.no_test_monitor else []
            run_script("train_simclr_cifar100.py", "--config", args.simclr_config,
                       "--data-root", args.data_root, "--output", args.checkpoint_dir,
                       "--device", args.device, *monitor_options)
        weights = official if official.is_file() else final
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")
    run_script("extract_cifar100_features.py", "--checkpoint", weights,
               "--data-root", args.data_root, "--output", args.features,
               "--device", args.device, "--test-limit", args.test_limit)


if __name__ == "__main__":
    main()

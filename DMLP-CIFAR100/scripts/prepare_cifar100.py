"""Prepare a shared CIFAR-10 or CIFAR-100 SimCLR feature cache from local data."""

import argparse
from pathlib import Path

from _common import PROJECT, read_json, run_script, sha256, simclr_official_checkpoint, verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("cifar10", "cifar100"), default="cifar100")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--features", type=Path)
    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "resnet50"),
                        help="override the training backbone and require it when reusing artifacts")
    parser.add_argument("--feature-normalization", choices=("l2", "none"),
                        help="default to l2 for new feature caches")
    parser.add_argument("--checkpoint", type=Path, help="use a trusted local checkpoint directly")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--simclr-config", type=Path)
    parser.add_argument("--test-limit", type=int, default=10000, help="limit only for a smoke cache")
    parser.add_argument("--no-test-monitor", action="store_true",
                        help="record meta-validation kNN only during any new pretraining")
    args = parser.parse_args()
    expected_backbone = args.backbone
    if expected_backbone is None and args.checkpoint is None:
        if args.simclr_config is not None:
            import yaml

            options = yaml.safe_load(args.simclr_config.read_text(encoding="utf-8"))
            if not isinstance(options, dict):
                parser.error("SimCLR YAML must contain a mapping")
            expected_backbone = options.get("backbone")
        if args.dataset == "cifar10":
            expected_backbone = expected_backbone or "resnet34"
        if expected_backbone not in (None, "resnet18", "resnet34", "resnet50"):
            parser.error("Invalid SimCLR backbone")
    cache_name = f"cifar10-{expected_backbone or 'resnet34'}" if args.dataset == "cifar10" else "cifar100"
    args.features = args.features or PROJECT / "features" / cache_name
    checkpoint_root = PROJECT / "checkpoints" / f"simclr_{args.dataset}"
    if args.dataset == "cifar10" and expected_backbone not in (None, "resnet34"):
        checkpoint_root /= expected_backbone
    args.checkpoint_dir = args.checkpoint_dir or checkpoint_root / "run0"
    args.simclr_config = args.simclr_config or PROJECT / "configs" / f"simclr_{args.dataset}.yaml"
    backbone_options = ["--backbone", expected_backbone] if expected_backbone else []
    normalization_options = (["--feature-normalization", args.feature_normalization]
                             if args.feature_normalization else [])

    if args.features.exists():
        manifest = args.features / "feature_metadata.json"
        if not manifest.is_file():
            parser.error(f"Incomplete feature cache: {args.features}. Choose a new --features path.")
        metadata = read_json(manifest)
        if metadata["dataset"] != args.dataset or metadata["test_rows"] != args.test_limit:
            parser.error("Feature cache does not match the requested dataset or test size")
        if expected_backbone is not None and metadata["backbone"] != expected_backbone:
            parser.error("Feature cache uses a different backbone. Choose a new --features path.")
        if args.feature_normalization is not None:
            expected = "per-image L2 over feature dimension" if args.feature_normalization == "l2" else "none"
            if metadata["feature_normalization"] != expected:
                parser.error("Feature cache uses different normalization. Choose a new --features path.")
        if args.checkpoint is not None and sha256(args.checkpoint) != metadata["checkpoint_sha256"]:
            parser.error("Existing cache uses a different checkpoint. Choose a new --features path.")
        for name, expected in metadata["sha256"].items():
            verified(args.features, name, expected)
        print(f"Reusing feature cache: {args.features.resolve()}", flush=True)
        return

    weights = args.checkpoint
    if weights is None:
        official = simclr_official_checkpoint(args.dataset, expected_backbone)
        final = args.checkpoint_dir / "final.pt"
        if official.is_file() or not final.is_file():
            monitor_options = ["--no-test-monitor"] if args.no_test_monitor else []
            run_script("train_simclr_cifar100.py", "--config", args.simclr_config, "--dataset", args.dataset,
                       "--data-root", args.data_root, "--output", args.checkpoint_dir,
                       "--device", args.device, *monitor_options, *backbone_options)
        weights = official if official.is_file() else final
    if not weights.is_file():
        parser.error(f"Checkpoint not found: {weights}")
    run_script("extract_cifar100_features.py", "--dataset", args.dataset, "--checkpoint", weights,
               "--data-root", args.data_root, "--output", args.features,
               "--device", args.device, "--test-limit", args.test_limit,
               *backbone_options, *normalization_options)


if __name__ == "__main__":
    main()

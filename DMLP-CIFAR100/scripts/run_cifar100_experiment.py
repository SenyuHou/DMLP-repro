"""Generate noisy labels, run DMLP correction and evaluate in one command."""

import argparse
from datetime import datetime
from pathlib import Path

from _common import PROJECT, read_json, run_script, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noise", nargs="+", type=int, default=[20, 50, 80, 90],
                        help="one or more symmetric noise percentages, e.g. 20 50 80 90")
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--features", type=Path, default=PROJECT / "features/cifar100")
    parser.add_argument("--noise-root", type=Path, default=PROJECT / "noisy_labels/cifar100")
    parser.add_argument("--results-root", type=Path, default=PROJECT / "results/cifar100")
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/dmlp_cifar100.yaml")
    parser.add_argument("--epochs", type=int, help="override the correction epoch count")
    args = parser.parse_args()
    if (any(not 0 <= pct <= 100 for pct in args.noise) or len(args.noise) != len(set(args.noise))
            or args.noise_seed < 0 or (args.epochs is not None and args.epochs < 1)):
        parser.error("Use distinct noise percentages in [0, 100], a nonnegative seed and positive epochs")

    manifest = args.features / "feature_metadata.json"
    if not manifest.is_file():
        parser.error("Feature cache missing. Run prepare_cifar100.py first or point --features at a cache.")
    cache_hash = sha256(manifest)
    tag = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    overrides = [] if args.epochs is None else ["--epochs", args.epochs]
    for pct in args.noise:
        rate = pct / 100
        setting = f"symmetric_{pct}"
        noise_dir = args.noise_root / f"{setting}_seed{args.noise_seed}"
        labels = noise_dir / "noisy_train_labels.npy"
        if noise_dir.exists():
            metadata_path = noise_dir / "noise_metadata.json"
            if not labels.is_file() or not metadata_path.is_file():
                parser.error(f"Incomplete noise cache: {noise_dir}. Choose a new --noise-root.")
            metadata = read_json(metadata_path)
            if (metadata["cache_manifest_sha256"] != cache_hash or metadata["mode"] != "symmetric"
                    or metadata["requested_rate"] != rate or metadata["seed"] != args.noise_seed
                    or metadata["labels_sha256"] != sha256(labels)):
                parser.error(f"Noise cache is inconsistent with this run: {noise_dir}. Choose another --noise-root.")
            print(f"Reusing noisy labels: {labels}", flush=True)
        else:
            run_script("generate_noisy_labels.py", "--features", args.features,
                       "--rate", rate, "--seed", args.noise_seed, "--output", noise_dir)

        result = args.results_root / setting / tag
        run_script("run_dmlp_correction.py", "--config", args.config, "--features", args.features,
                   "--noisy-labels", labels, "--output", result, "--device", args.device, *overrides)
        evaluation = result / "evaluation"
        run_script("evaluate_purification.py", "--features", args.features, "--noisy-labels", labels,
                   "--correction", result, "--output", evaluation, "--device", args.device)
        print(f"{pct}% results: {(evaluation / 'metrics.json').resolve()}", flush=True)


if __name__ == "__main__":
    main()

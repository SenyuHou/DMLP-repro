"""Shared file contracts for the CIFAR-100 stages."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]


def simclr_official_checkpoint(dataset, backbone=None):
    root = PROJECT / "checkpoints" / f"simclr_{dataset}"
    preset_backbone = "resnet34" if dataset == "cifar10" else "resnet50"
    if backbone is not None and backbone != preset_backbone:
        root /= backbone
    return root / "official.pt"


def configured_parser(description, filename):
    import yaml

    # Resolve the config first without consuming --help before adding YAML arguments.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=PROJECT / "configs" / filename)
    defaults, _ = config_parser.parse_known_args()
    parser = argparse.ArgumentParser(description=description, parents=[config_parser])
    original = yaml.safe_load((PROJECT / "configs" / filename).read_text(encoding="utf-8"))
    override = yaml.safe_load(defaults.config.read_text(encoding="utf-8"))
    if not isinstance(override, dict) or set(override) - set(original):
        parser.error("YAML must contain only supported configuration keys")
    for key, value in {**original, **override}.items():
        kind = type(original[key])
        if kind in (int, float) and (isinstance(value, bool) or not isinstance(value, (int, float))):
            parser.error(f"invalid YAML value for {key}")
        if kind is int and not isinstance(value, int) or kind is str and not isinstance(value, str):
            parser.error(f"invalid YAML value for {key}")
        parser.add_argument("--" + key.replace("_", "-"), type=kind, default=value,
                            help=f"configuration value (default: {value})")
    return parser


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified(root, name, expected):
    path = root / name
    if sha256(path) != expected:
        raise ValueError(f"Artifact hash differs from its manifest: {path}")
    return path


def load_npy(path, mmap_mode=None):
    return np.load(path, allow_pickle=False, mmap_mode=mmap_mode)


def label_array(values, rows, classes):
    if (values.shape != (rows,) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values >= classes)):
        raise ValueError(f"Expected {rows} integral labels in [0, {classes})")
    return values.astype(np.int64, copy=False)


def fixed_split(rows, meta_size, seed):
    if not 0 < meta_size < rows:
        raise ValueError("Meta size must be smaller than the training image count")
    order = np.random.default_rng(seed).permutation(rows)
    return order[meta_size:], order[:meta_size]


def load_split(path, rows):
    with np.load(path, allow_pickle=False) as bundle:
        train = bundle["train_indices"]
        meta = bundle["meta_indices"]
    if (train.ndim != 1 or meta.ndim != 1 or train.dtype.kind not in "iu"
            or meta.dtype.kind not in "iu" or not len(train) or not len(meta)
            or not np.array_equal(np.sort(np.concatenate((train, meta))), np.arange(rows))):
        raise ValueError("Split must partition dataset row indices exactly once")
    return train, meta


def set_seed(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def config_record(args):
    return {key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()}


def run_script(name, *arguments):
    command = [sys.executable, "-u", str(PROJECT / "scripts" / name), *map(str, arguments)]
    result = subprocess.run(command, check=False)
    if result.returncode:
        raise SystemExit(result.returncode)

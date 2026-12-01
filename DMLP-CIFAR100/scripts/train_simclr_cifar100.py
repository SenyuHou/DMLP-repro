"""Train or reuse a local CIFAR-10 or CIFAR-100 SimCLR checkpoint."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from _common import (
    config_record, configured_parser, fixed_split, set_seed, simclr_official_checkpoint, write_json,
)
from _simclr import BACKBONES, DATASETS, Views, contrastive_loss, encoder_for, load_checkpoint
from _simclr_monitor import KNNMonitor


def main():
    parser = configured_parser(__doc__, "simclr_cifar100.yaml")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pretrained-checkpoint", type=Path,
                        help="trusted, protocol-matched local checkpoint in project format")
    parser.add_argument("--train-limit", type=int, default=50000)
    parser.add_argument("--image-limit", type=int,
                        help="limit pretraining images for a local smoke test")
    parser.add_argument("--max-steps", type=int, help="stop after this many optimizer steps")
    parser.add_argument("--no-test-monitor", action="store_true",
                        help="record meta-validation kNN only")
    parser.add_argument("--monitor-test-limit", type=int, help="limit test probe for a small debug run")
    args = parser.parse_args()
    if args.monitor_test_limit is None:
        small_run = args.train_limit < 50000 or args.image_limit is not None or args.max_steps is not None
        args.monitor_test_limit = min(128, args.train_limit) if small_run else 10000
    if (args.dataset not in DATASETS or args.backbone not in BACKBONES
            or args.pretrain_scope not in ("all-train", "non-meta")
            or min(args.epochs, args.checkpoint_every, args.projection_dim) < 1
            or args.batch_size < 2 or args.workers < 0 or args.temperature <= 0
            or args.lr <= 0 or args.weight_decay < 0
            or min(args.monitor_reference_size, args.monitor_k) < 1
            or not 0 < args.monitor_temperature
            or not 1 <= args.monitor_test_limit <= 10000
            or not 0 < args.meta_size < args.train_limit <= 50000
            or (args.max_steps is not None and args.max_steps < 1)
            or (args.image_limit is not None and args.image_limit < 2)):
        parser.error("Invalid SimCLR configuration")
    candidate = args.pretrained_checkpoint or simclr_official_checkpoint(args.dataset, args.backbone)
    if args.pretrained_checkpoint is not None or candidate.is_file():
        checkpoint = load_checkpoint(candidate, dataset=args.dataset)
        expected = config_record(args)
        fields = ("backbone", "pretrain_scope", "train_limit", "meta_size", "split_seed")
        if (checkpoint["steps"] < 1 or checkpoint["config"].get("image_limit") is not None
                or checkpoint["config"].get("max_steps") is not None
                or any(checkpoint["config"].get(field) != expected[field] for field in fields)):
            raise ValueError(f"Local checkpoint does not match requested {args.dataset} pretraining protocol")
        print(f"Using protocol-matched local checkpoint: {candidate.resolve()}", flush=True)
        return

    set_seed(args.seed)
    device = torch.device(args.device)
    dataset_type = DATASETS[args.dataset]
    dataset = dataset_type(args.data_root, train=True, download=False)
    images = dataset.data[:args.train_limit]
    train, meta = fixed_split(len(images), args.meta_size, args.split_seed)
    indices = (range(len(images)) if args.pretrain_scope == "all-train" else train)
    if args.image_limit is not None:
        indices = indices[:args.image_limit]
    if len(indices) < 2:
        parser.error("SimCLR requires at least two pretraining images")
    loader = DataLoader(
        Views(images, indices, dataset=args.dataset), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        drop_last=len(indices) % args.batch_size == 1,
        persistent_workers=args.workers > 0,
    )
    encoder, dim = encoder_for(args.backbone)
    encoder.to(device)
    head = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                         nn.Linear(dim, args.projection_dim)).to(device)
    optimizer = torch.optim.SGD(list(encoder.parameters()) + list(head.parameters()),
                                lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    args.output.mkdir(parents=True, exist_ok=False)
    config = config_record(args)
    write_json(args.output / "arguments.json", config)
    test = None if args.no_test_monitor else dataset_type(args.data_root, train=False, download=False)
    monitor = KNNMonitor(dataset, test, train, meta, args, device)
    steps = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        epoch_steps = 0
        with tqdm(loader, desc=f"SimCLR {epoch}/{args.epochs}", unit="batch",
                  leave=False, disable=None) as progress:
            for first, second in progress:
                images_pair = torch.cat((first, second)).to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=amp):
                    outputs = head(encoder(images_pair))
                loss = contrastive_loss(outputs, args.temperature)
                value = loss.item()
                if not torch.isfinite(loss).item():
                    raise ValueError("Nonfinite SimCLR loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += value
                epoch_steps += 1
                steps += 1
                if args.max_steps is not None and steps >= args.max_steps:
                    break
        schedule.step()
        done = epoch == args.epochs or (args.max_steps is not None and steps >= args.max_steps)
        if done or epoch % args.checkpoint_every == 0:
            checkpoint = {
                "format_version": 1, "dataset": args.dataset, "config": config,
                "backbone": encoder.state_dict(), "projection_head": head.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": schedule.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "steps": steps,
                "pretrain_image_count": len(indices), "train_indices": train.tolist(),
                "meta_indices": meta.tolist(),
            }
            torch.save(checkpoint, args.output / f"epoch_{epoch:04d}.pt")
            if done:
                torch.save(checkpoint, args.output / "final.pt")
        entry = {"epoch": epoch, "steps": steps, "loss": total_loss / epoch_steps,
                 **monitor.evaluate(encoder)}
        history.append(entry)
        with (args.output / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
        print(json.dumps(entry, allow_nan=False), flush=True)
        if done:
            break
    write_json(args.output / "training_metrics.json", history)


if __name__ == "__main__":
    main()

"""Train a small CIFAR-10 SimCLR encoder and export features in dataset order."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18
from PIL import Image
from tqdm import tqdm


NORMALIZE = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))


class ContrastiveViews(Dataset):
    def __init__(self, images):
        self.images = images
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            NORMALIZE,
        ])

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[index])
        return self.transform(image), self.transform(image)


def simclr_loss(projections):
    normalized = F.normalize(projections.float(), dim=1)
    batch_size = len(normalized) // 2
    indices = torch.arange(2 * batch_size, device=projections.device)
    positives = (indices + batch_size) % len(normalized)
    scores = normalized @ normalized.T / 0.5
    scores.fill_diagonal_(float("-inf"))
    return F.cross_entropy(scores, positives)


def extract_features(images, args, destination):
    device = torch.device(args.device)
    encoder = resnet18()
    encoder.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    encoder.maxpool = nn.Identity()
    dim = encoder.fc.in_features
    encoder.fc = nn.Identity()
    encoder.to(device)
    projector = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, 128)).to(device)
    loader = DataLoader(
        ContrastiveViews(images), batch_size=args.ssl_batch, shuffle=True,
        num_workers=args.workers, pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    optimizer = torch.optim.SGD(
        list(encoder.parameters()) + list(projector.parameters()),
        lr=0.1, momentum=0.9, weight_decay=1e-4,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.ssl_epochs)
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    for epoch in range(args.ssl_epochs):
        total = torch.zeros((), device=device)
        with tqdm(loader, desc=f"SimCLR {epoch + 1}/{args.ssl_epochs}", unit="batch",
                  leave=False, disable=None, dynamic_ncols=True) as progress:
            for first, second in progress:
                views = torch.cat((first, second)).to(device)
                optimizer.zero_grad()
                with torch.cuda.amp.autocast(enabled=amp):
                    output = projector(encoder(views))
                loss = simclr_loss(output)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.detach()
        schedule.step()
        mean_loss = total.item() / len(loader)
        if not np.isfinite(mean_loss):
            raise ValueError("SimCLR produced a nonfinite loss")
        print(f"simclr_epoch={epoch + 1}/{args.ssl_epochs} loss={mean_loss:.6f}", flush=True)

    encoder.eval()
    torch.save(encoder.state_dict(), destination.parent / "simclr_encoder.pt")
    batches = torch.from_numpy(images).permute(0, 3, 1, 2).split(args.ssl_batch)
    extracted = []
    with torch.no_grad(), tqdm(batches, desc="CIFAR-10 features", unit="batch",
                               disable=None, dynamic_ncols=True) as progress:
        for batch in progress:
            inputs = NORMALIZE(batch.to(device, dtype=torch.float32) / 255)
            extracted.append(encoder(inputs).cpu())
    np.save(destination, torch.cat(extracted).numpy())

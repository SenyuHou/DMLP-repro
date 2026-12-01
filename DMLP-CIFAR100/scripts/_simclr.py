"""CIFAR ResNet backbone, contrastive views and checkpoint schema."""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.utils.data import Dataset
from torchvision import datasets, models, transforms


DATASETS = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
BACKBONES = {"resnet18": models.resnet18, "resnet34": models.resnet34, "resnet50": models.resnet50}
PIXEL_MEAN = (0.5071, 0.4867, 0.4408)
PIXEL_STD = (0.2675, 0.2565, 0.2761)
PIXEL_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": (PIXEL_MEAN, PIXEL_STD),
}


def encoder_for(name):
    model = BACKBONES[name]()
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    dim = model.fc.in_features
    model.fc = nn.Identity()
    return model, dim


class Views(Dataset):
    def __init__(self, images, indices, *, dataset="cifar100"):
        mean, std = PIXEL_STATS[dataset]
        self.images = images
        self.indices = indices
        self.augment = transforms.Compose([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image = Image.fromarray(self.images[self.indices[index]])
        return self.augment(image), self.augment(image)


def contrastive_loss(projections, temperature):
    projected = F.normalize(projections.float(), dim=1)
    indices = torch.arange(len(projected), device=projected.device)
    positives = (indices + len(projected) // 2) % len(projected)
    scores = projected @ projected.T / temperature
    scores.fill_diagonal_(-float("inf"))
    return F.cross_entropy(scores, positives)


def load_checkpoint(path, *, dataset="cifar100"):
    # This project uses local, trusted checkpoints from the training stage.
    checkpoint = torch.load(path, map_location="cpu")
    if checkpoint["dataset"] != dataset or checkpoint["format_version"] != 1:
        raise ValueError(f"Expected a {dataset} SimCLR checkpoint in project format, "
                         f"got {checkpoint['dataset']}")
    return checkpoint


def infer_features(encoder, images, batch_size, device, *, normalize=True, dataset="cifar100"):
    pixel_mean, pixel_std = PIXEL_STATS[dataset]
    mean = torch.tensor(pixel_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(pixel_std, device=device).view(1, 3, 1, 1)
    rows = []
    with torch.no_grad():
        for start in range(0, len(images), batch_size):
            batch = torch.from_numpy(images[start:start + batch_size]).permute(0, 3, 1, 2)
            pixels = batch.to(device, dtype=torch.float32).div_(255)
            features = encoder((pixels - mean) / std)
            if not torch.isfinite(features).all() or (features.norm(dim=1) == 0).any():
                raise ValueError("Backbone emitted a nonfinite or zero feature vector")
            if normalize:
                features = F.normalize(features, p=2, dim=1)
            rows.append(features.cpu().numpy())
    return np.concatenate(rows)

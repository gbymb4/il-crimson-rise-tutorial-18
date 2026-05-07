from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from common.config import SessionConfig


# STL-10 per-channel statistics (computed over the full training split)
STL10_MEAN = (0.4467, 0.4398, 0.4066)
STL10_STD  = (0.2603, 0.2566, 0.2713)

# Human-readable class names (index matches dataset label)
STL10_CLASSES = [
    "airplane", "bird", "car", "deer", "dog",
    "horse", "monkey", "ship", "truck", "frog",
]


def _val_transform(image_size: int) -> transforms.Compose:
    """Deterministic validation transform: resize and normalise only."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])


def create_dataloaders(
    config: SessionConfig,
    train_transform: Optional[transforms.Compose] = None,
) -> Tuple[DataLoader, DataLoader]:
    """Create STL-10 train and validation DataLoaders.

    Args:
        config:          Session configuration (image size, subset sizes, etc.).
        train_transform: Augmentation pipeline for the training split.
                         If None, a plain resize + normalise transform is used
                         (no augmentation — the baseline policy).

    The validation split always uses a plain resize + normalise transform so
    that accuracy numbers are comparable across augmentation policies.
    """
    if config.dataset_name.upper() != "STL10":
        raise ValueError(f"Unsupported dataset_name: {config.dataset_name!r}")

    if train_transform is None:
        train_transform = transforms.Compose([
            transforms.Resize((config.image_size, config.image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(STL10_MEAN, STL10_STD),
        ])

    val_tf = _val_transform(config.image_size)

    train_base = datasets.STL10(
        root=str(config.data_root),
        split="train",
        transform=train_transform,
        download=True,
    )
    val_base = datasets.STL10(
        root=str(config.data_root),
        split="test",
        transform=val_tf,
        download=True,
    )

    train_count = min(config.train_size, len(train_base))
    val_count   = min(config.val_size,   len(val_base))

    train_subset = Subset(train_base, list(range(train_count)))
    val_subset   = Subset(val_base,   list(range(val_count)))

    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_subset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    return train_loader, val_loader

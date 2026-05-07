from torchvision import transforms

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    train_transform = transforms.Compose([
        transforms.Resize((96, 96), antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(96, padding=8),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0),
    ])
    return AugmentationPolicy(name="combined_aug", train_transform=train_transform)

from torchvision import transforms
from torchvision.transforms import AutoAugmentPolicy

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    train_transform = transforms.Compose([
        transforms.Resize((96, 96), antialias=True),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.AutoAugment(policy=AutoAugmentPolicy.IMAGENET),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])
    return AugmentationPolicy(name="autoaugment", train_transform=train_transform)

from torchvision import transforms

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    """Baseline policy: no augmentation.

    Training images receive only a resize and normalise — identical to the
    validation transform.  This is the reference point that should show the
    largest train/val accuracy gap (most overfitting).

    This file is provided and should NOT be modified.
    """
    train_transform = transforms.Compose([
        transforms.Resize((96, 96), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(STL10_MEAN, STL10_STD),
    ])
    return AugmentationPolicy(name="baseline_no_aug", train_transform=train_transform)

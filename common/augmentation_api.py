from dataclasses import dataclass

from torchvision import transforms


@dataclass
class AugmentationPolicy:
    """Container for a named training augmentation pipeline.

    Attributes:
        name:            Short human-readable label used in plots and logs.
        train_transform: torchvision transform applied to training images only.
                         Validation images always use a plain resize + normalise
                         transform regardless of which policy is active.
    """

    name: str
    train_transform: transforms.Compose

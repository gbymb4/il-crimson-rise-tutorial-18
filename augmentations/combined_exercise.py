from torchvision import transforms

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    """
    STUDENT EXERCISE: Implement a combined heavy augmentation policy.

    This policy stacks all three augmentation families together:
    geometric  +  colour  +  erasing (cutout)

    -------------------------------------------------------------------------
    TODO 1 — Geometric transforms (same as geometric_exercise.py)
    -------------------------------------------------------------------------
        transforms.RandomHorizontalFlip(p=0.5)
        transforms.RandomCrop(96, padding=8)

    -------------------------------------------------------------------------
    TODO 2 — Colour jitter (same as color_exercise.py)
    -------------------------------------------------------------------------
        transforms.ColorJitter(brightness=0.4, contrast=0.4,
                                saturation=0.4, hue=0.1)

    -------------------------------------------------------------------------
    TODO 3 — ToTensor and Normalize
    -------------------------------------------------------------------------
    These convert the PIL image to a tensor and standardise pixel values.
    They must come BEFORE RandomErasing (see TODO 4):

        transforms.ToTensor()
        transforms.Normalize(STL10_MEAN, STL10_STD)

    -------------------------------------------------------------------------
    TODO 4 — RandomErasing  ← IMPORTANT: this goes AFTER Normalize
    -------------------------------------------------------------------------
    RandomErasing randomly replaces a rectangular patch of the image with
    random noise.  This is also called "Cutout".

    Why it helps: it forces the model to use context from the whole image
    rather than relying on one distinctive region.  For example, if the bird's
    head is erased, the model must use the wings and body to still identify it.

    IMPORTANT ORDER NOTE:
    Unlike the other transforms, RandomErasing operates on *tensors* not PIL
    images.  It must come AFTER transforms.ToTensor() and transforms.Normalize().

        transforms.RandomErasing(
            p=0.5,                    # apply erasing with 50% probability
            scale=(0.02, 0.2),        # erased area is 2%–20% of the image
            ratio=(0.3, 3.3),         # aspect ratio of the erased rectangle
            value=0,                  # fill erased region with zeros
        )

    -------------------------------------------------------------------------
    TODO 5 — Return AugmentationPolicy
    -------------------------------------------------------------------------
        return AugmentationPolicy(name="combined_aug", train_transform=...)

    -------------------------------------------------------------------------
    Full pipeline order (all 6 steps):
    -------------------------------------------------------------------------
        Compose([
            RandomHorizontalFlip,   # PIL image transform
            RandomCrop,             # PIL image transform
            ColorJitter,            # PIL image transform
            ToTensor,               # converts PIL → tensor
            Normalize,              # standardises pixel values
            RandomErasing,          # tensor transform — MUST be last
        ])

    -------------------------------------------------------------------------
    Sanity check:
    -------------------------------------------------------------------------
        from augmentations.combined_exercise import build_augmentation_policy
        import torch
        from PIL import Image
        import numpy as np

        policy = build_augmentation_policy()
        dummy_pil = Image.fromarray(np.zeros((96, 96, 3), dtype="uint8"))
        out = policy.train_transform(dummy_pil)
        print(out.shape)   # torch.Size([3, 96, 96])
    """
    raise NotImplementedError(
        "Implement build_augmentation_policy() in augmentations/combined_exercise.py "
        "and remove this exception."
    )

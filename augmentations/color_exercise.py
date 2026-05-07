from torchvision import transforms

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    """
    STUDENT EXERCISE: Implement a colour augmentation policy.

    -------------------------------------------------------------------------
    What is colour augmentation?
    -------------------------------------------------------------------------
    Colour transforms randomly change the brightness, contrast, saturation,
    or hue of the image.  They teach the model that the same object looks
    different under different lighting conditions, times of day, or camera
    settings — and should still be recognised.

    -------------------------------------------------------------------------
    TODO 1 — RandomHorizontalFlip(p=0.5)
    -------------------------------------------------------------------------
    Keep this from the geometric policy — it is cheap and almost always helps:

        transforms.RandomHorizontalFlip(p=0.5)

    -------------------------------------------------------------------------
    TODO 2 — ColorJitter(brightness, contrast, saturation, hue)
    -------------------------------------------------------------------------
    Randomly adjusts each colour property within the specified range.

    Why it helps: an image of a deer at noon and at sunset look very different
    in colour and lighting, but it is still a deer.

        transforms.ColorJitter(
            brightness=0.4,   # varies brightness by up to ±40%
            contrast=0.4,     # varies contrast by up to ±40%
            saturation=0.4,   # varies colour richness by up to ±40%
            hue=0.1,          # shifts the hue by up to ±10% of the colour wheel
        )

    -------------------------------------------------------------------------
    TODO 3 — ToTensor and Normalize
    -------------------------------------------------------------------------
    ColorJitter operates on PIL images so it must come BEFORE ToTensor:

        transforms.ToTensor()
        transforms.Normalize(STL10_MEAN, STL10_STD)

    -------------------------------------------------------------------------
    TODO 4 — Return AugmentationPolicy
    -------------------------------------------------------------------------
        return AugmentationPolicy(name="color_aug", train_transform=...)

    -------------------------------------------------------------------------
    Sanity check:
    -------------------------------------------------------------------------
        from augmentations.color_exercise import build_augmentation_policy
        policy = build_augmentation_policy()
        print(policy.name)              # color_aug
        print(policy.train_transform)   # should list 4 transforms
    """
    raise NotImplementedError(
        "Implement build_augmentation_policy() in augmentations/color_exercise.py "
        "and remove this exception."
    )

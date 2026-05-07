from torchvision import transforms

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    """
    STUDENT EXERCISE: Implement a geometric augmentation policy.

    -------------------------------------------------------------------------
    What is geometric augmentation?
    -------------------------------------------------------------------------
    Geometric transforms change the position, size, or orientation of objects
    in the image without changing their colour.  They teach the model that an
    object is still the same object even if it appears in a slightly different
    location or is flipped left/right.

    -------------------------------------------------------------------------
    TODO 1 — RandomHorizontalFlip(p=0.5)
    -------------------------------------------------------------------------
    Flips the image left-to-right with 50% probability.

    Why it helps: a car facing left and a car facing right are both cars.
    The model should not have to learn both orientations separately.

        transforms.RandomHorizontalFlip(p=0.5)

    -------------------------------------------------------------------------
    TODO 2 — RandomCrop(size, padding)
    -------------------------------------------------------------------------
    Pads the image by `padding` pixels on each side, then randomly crops
    back to the original size.  This shifts the object slightly off-centre.

    Why it helps: objects don't always appear perfectly centred in real photos.
    Random cropping teaches the model to handle off-centre subjects.

        transforms.RandomCrop(96, padding=8)

        # padding=8 adds 8 blank pixels on every edge, making the image
        # 112×112, then a random 96×96 crop is taken.

    -------------------------------------------------------------------------
    TODO 3 — ToTensor and Normalize
    -------------------------------------------------------------------------
    These must always be last in the pipeline (after all PIL-image transforms):

        transforms.ToTensor()
        transforms.Normalize(STL10_MEAN, STL10_STD)

    -------------------------------------------------------------------------
    TODO 4 — Return AugmentationPolicy
    -------------------------------------------------------------------------
    Wrap your transforms.Compose([...]) and return:

        return AugmentationPolicy(name="geometric_aug", train_transform=...)

    -------------------------------------------------------------------------
    Sanity check — run this before full training:
    -------------------------------------------------------------------------
        from augmentations.geometric_exercise import build_augmentation_policy
        policy = build_augmentation_policy()
        print(policy.name)              # geometric_aug
        print(policy.train_transform)   # should list 4 transforms
    """
    raise NotImplementedError(
        "Implement build_augmentation_policy() in augmentations/geometric_exercise.py "
        "and remove this exception."
    )

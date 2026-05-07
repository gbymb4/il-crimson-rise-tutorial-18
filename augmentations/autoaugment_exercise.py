from torchvision import transforms
from torchvision.transforms import AutoAugmentPolicy

from common.augmentation_api import AugmentationPolicy
from common.data import STL10_MEAN, STL10_STD


def build_augmentation_policy() -> AugmentationPolicy:
    """
    EXTENSION EXERCISE: AutoAugment — let the computer choose the augmentation.

    -------------------------------------------------------------------------
    Background
    -------------------------------------------------------------------------
    In this session you hand-picked three augmentation techniques and combined
    them manually.  But how do you know those are the *best* choices?

    In 2018, researchers at Google asked the same question and came up with
    AutoAugment: a method that trains a separate reinforcement-learning agent
    to search through thousands of augmentation combinations and find the
    policy that improves accuracy the most.  The result — a list of transforms
    with specific probabilities and magnitudes — was then published as a fixed
    policy that anyone can reuse.

    torchvision includes the result of that search directly:
        transforms.AutoAugment(policy=AutoAugmentPolicy.IMAGENET)

    One line replaces all your hand-designed choices from Steps 2-4.

    -------------------------------------------------------------------------
    TODO 1 — Add AutoAugment to the pipeline
    -------------------------------------------------------------------------
    AutoAugment operates on PIL images, so it goes BEFORE ToTensor:

        transforms.AutoAugment(policy=AutoAugmentPolicy.IMAGENET)

    -------------------------------------------------------------------------
    TODO 2 — Complete the pipeline
    -------------------------------------------------------------------------
    A recommended full pipeline:

        transforms.Compose([
            transforms.Resize((96, 96), antialias=True),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.AutoAugment(policy=AutoAugmentPolicy.IMAGENET),
            transforms.ToTensor(),
            transforms.Normalize(STL10_MEAN, STL10_STD),
        ])

    -------------------------------------------------------------------------
    TODO 3 — Return AugmentationPolicy
    -------------------------------------------------------------------------
        return AugmentationPolicy(name="autoaugment", train_transform=...)

    -------------------------------------------------------------------------
    Questions to think about after running:
    -------------------------------------------------------------------------
    - Does AutoAugment beat your hand-designed combined_aug policy?
    - Look at augmented_samples.png — AutoAugment applies transforms you never
      considered (posterise, solarise, shear).  Do any of them look strange?
    - AutoAugment was optimised on ImageNet (1.2M images, 1000 classes).
      Our STL-10 subset has 1,500 images and 10 classes.  Does that mismatch
      explain the results you observe?
    """
    raise NotImplementedError(
        "Implement build_augmentation_policy() in augmentations/autoaugment_exercise.py "
        "and remove this exception."
    )

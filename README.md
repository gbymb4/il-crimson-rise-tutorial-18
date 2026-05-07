# Machine Learning Session 18: Data Augmentation
## Teaching a Model to Generalise with Less Data

### Session Overview
**Duration**: 1 hour
**Prerequisites**: Completed Session 16 (SimpleCNN, STL-10, cross-entropy loss, PyTorch training loops)
**Goal**: Understand overfitting on small datasets, then fix it by implementing three progressively stronger augmentation policies
**Dataset**: STL-10 (96×96 natural images, 10 classes, 1,500 train / 400 val) — same as Session 16

---

### Session Timeline

| Time        | Activity                                                              |
|-------------|-----------------------------------------------------------------------|
| 0:00 - 0:10 | 1. Motivation: overfitting and the train/val accuracy gap            |
| 0:10 - 0:25 | 2. Guided demo: what augmentation does and why it works              |
| 0:25 - 0:55 | 3. Solo exercise: implement geometric, colour, and combined policies |
| 0:55 - 1:00 | 4. Compare all four policies and discuss the results                 |

---

## 1. Session Objective

By the end of this session, you will be able to:
- Explain what overfitting is and how to spot it on a training curve
- Explain why augmentation reduces overfitting
- Implement a geometric augmentation policy (flip + crop)
- Implement a colour augmentation policy (ColorJitter)
- Combine multiple augmentations correctly, including RandomErasing
- Read a model summary table and explain why one policy outperforms another

---

## 2. The Problem: Overfitting on Small Datasets

A model **overfits** when it memorises the training data instead of learning to generalise.

**How to spot it on a training curve:**
```
train accuracy: ████████████ 90%   ← keeps climbing
val accuracy:   ██████       55%   ← stops improving
```
The gap between train and val accuracy is the overfitting signal.  A large gap
means the model has learned patterns specific to the training images — lighting,
exact positions, precise colours — that do not appear in the validation set.

**Why small datasets overfit more:**
With only 1,500 training images, the model sees the same images every epoch.
After a few epochs it starts to remember them rather than understand them.
A model trained on millions of images is much less likely to memorise any one
example.

---

## 3. Solution 1: Geometric Augmentation

**What it does:** randomly changes the *position* of objects in the image.

```
RandomHorizontalFlip(p=0.5)
    Original: 🐶→          Flipped: ←🐶
    The model should recognise a dog facing either direction.

RandomCrop(96, padding=8)
    Adds 8 blank pixels on each side → 112×112
    Takes a random 96×96 crop → object appears at a different position
    The model should recognise a car even if it is slightly off-centre.
```

**Effect on overfitting:**
The model cannot memorise exact pixel positions because they change every epoch.
The training accuracy will be slightly lower than baseline, but the val accuracy
gap should shrink.

---

## 4. Solution 2: Colour Augmentation

**What it does:** randomly changes the *appearance* of objects in the image.

```
ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
    brightness=0.4  →  image may be 60%–140% as bright as normal
    contrast=0.4    →  difference between light/dark areas varies ±40%
    saturation=0.4  →  colours may be washed out or over-saturated
    hue=0.1         →  overall colour tone shifts slightly
```

**Effect on overfitting:**
A deer at noon and at sunset look very different in colour and lighting.
ColorJitter teaches the model to focus on shape and texture rather than exact
colour values.

---

## 5. Solution 3: Combined Heavy Augmentation

**What it does:** stacks all three augmentation families together, including
**RandomErasing** (also called Cutout).

```
Pipeline:
    RandomHorizontalFlip   ←  geometric
    RandomCrop             ←  geometric
    ColorJitter            ←  colour
    ToTensor               ←  PIL → tensor (required before RandomErasing)
    Normalize              ←  standardise pixel values
    RandomErasing          ←  tensor transform — must come last!
```

**RandomErasing** replaces a random rectangular patch with zeros.

```
Original:                Erased:
┌─────────────────┐      ┌─────────────────┐
│  🐦             │      │  🐦             │
│      feathers   │  →   │      ████████   │
│         feet    │      │         feet    │
└─────────────────┘      └─────────────────┘
```

The model can no longer rely on a single distinctive region.  If the bird's
wing is erased, it must use the beak, feet, and body to still identify it.

**IMPORTANT — transform order:**
`RandomErasing` operates on *tensors*, not PIL images.  It must come after
`ToTensor()` and `Normalize()`.  All other transforms (Flip, Crop, ColorJitter)
must come *before* `ToTensor()`.

---

## 6. Dataset: STL-10

| Property       | Value                                               |
|----------------|-----------------------------------------------------|
| Source         | `torchvision.datasets.STL10` (auto-download)        |
| Image size     | 96 × 96 pixels, RGB                                |
| Classes        | 10 (airplane, bird, car, deer, dog, horse, monkey, ship, truck, frog) |
| Train split    | 5,000 labelled images (we use 1,500)                |
| Val split      | 8,000 test images (we use 400)                      |

The same dataset was used in Session 16 and is already downloaded into `data/`
if you completed that session.

---

## 7. Repository Structure

```
il-crimson-rise-tutorial-18/
  README.md
  STUDENT_WORK_ON_FILES.md      # start here
  requirements.txt
  common/
    augmentation_api.py         # AugmentationPolicy dataclass
    config.py                   # SessionConfig
    data.py                     # STL-10 dataloaders (accepts a train_transform)
    engine.py                   # train / validation loops
    metrics.py                  # top-1 accuracy helper
    viz.py                      # augmentation grid + training curves + bar chart
    seed.py                     # reproducibility helpers
    pipeline.py                 # run_suite — trains SimpleCNN per policy
    problem_api.py              # ProblemDefinition interface
    problem_exercise.py         # STUDENT TODO: loss + postprocess (warm-up)
  augmentations/
    baseline_aug.py             # PROVIDED: no augmentation baseline
    geometric_exercise.py       # STUDENT TODO: flip + crop
    color_exercise.py           # STUDENT TODO: ColorJitter
    combined_exercise.py        # STUDENT TODO: geometric + colour + erasing
    autoaugment_exercise.py     # EXTENSION (if time permits): AutoAugment
  models/
    simple_cnn.py               # PROVIDED: fixed 4-stage CNN (do not modify)
  solutions/
    problem_solution.py         # reference loss
    geometric_solution.py       # reference geometric policy
    color_solution.py           # reference colour policy
    combined_solution.py        # reference combined policy
    autoaugment_solution.py     # reference AutoAugment policy
  run_student_models.py         # runs baseline + student exercises
  run_solution_models.py        # runs baseline + reference solutions
```

---

## 8. What the Pipeline Compares

Unlike previous sessions, **the model architecture is fixed** (SimpleCNN).
What changes across the four runs is the augmentation applied to training data.

| Policy              | What changes on training images      |
|---------------------|--------------------------------------|
| `baseline_no_aug`   | Nothing — identical to val transform |
| `geometric_aug`     | Random flip + random position shift  |
| `color_aug`         | Random brightness/contrast/hue       |
| `combined_aug`      | Geometric + colour + random erasing  |

Each run trains a fresh copy of SimpleCNN from scratch with the same random
seed, so any accuracy difference is caused by the data pipeline, not by
lucky weight initialisation.

---

## 9. Output Files

For each policy in `runs/session18/<suite>/<policy_name>/`:
- `augmented_samples.png` — 8 training images showing what the augmentation looks like
- `training_curves.png` — train vs val loss and accuracy over 10 epochs
- `predictions.png` — val images with predicted labels
- `best_model.pth` — saved weights (best val accuracy)

At the suite level:
- `policy_comparison.png` — bar chart of final val accuracy for all four policies
- `summary.txt` — table of val accuracy and overfitting gap per policy

---

## 10. Execution Workflow

Install dependencies:
```bash
pip install -r requirements.txt
```

Run student pipeline (downloads STL-10 on first run, ~2.5 GB):
```bash
python run_student_models.py
```

Run reference pipeline (instructor):
```bash
python run_solution_models.py
```

Override defaults:
```bash
python run_student_models.py --epochs 5 --batch-size 64
```

---

## 11. Success Criteria

- Student pipeline completes without `NotImplementedError`.
- `geometric_aug` achieves a smaller overfitting gap than `baseline_no_aug`.
- `color_aug` achieves a smaller overfitting gap than `baseline_no_aug`.
- `combined_aug` achieves the highest val accuracy of the four policies.
- All four policies train in under 20 minutes on CPU.

---

## 12. Extension: AutoAugment (if time permits)

All the augmentation policies in Steps 2–4 were designed by hand.  But how do
you know those are the *best* choices?

In 2018, researchers at Google asked the same question and built **AutoAugment**:
a method that trains a reinforcement-learning agent to search through thousands
of augmentation combinations automatically.  The winning policy was published
and is available directly in torchvision as a single transform.

**Exercise:** implement `augmentations/autoaugment_exercise.py` and add it to
the comparison by uncommenting the two marked lines in `run_student_models.py`.

**Questions to discuss afterwards:**
- Does AutoAugment beat your hand-designed `combined_aug`?
- Look at `augmented_samples.png` for AutoAugment — it applies transforms you
  never considered (posterise, solarise, shear).  Do any look strange?
- AutoAugment was searched on ImageNet (1.2M images, 1000 classes).  Our
  subset has 1,500 images and 10 classes.  Does that mismatch affect results?

---

## 13. Optional Homework

- Try `RandomRotation(degrees=15)` — does rotating images further help?
- Increase `ColorJitter` values to `brightness=0.8, hue=0.2` — does more aggressive colour jitter help or hurt?
- Try `RandomGrayscale(p=0.2)` — what happens when 20% of training images lose their colour entirely?
- Add `RandomErasing` to the geometric policy (without colour jitter) — which matters more: colour or erasing?
- Plot the `augmented_samples.png` files side by side — what visual differences do you notice between policies?

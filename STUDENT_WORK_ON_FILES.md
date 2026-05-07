# Student Work Plan (Session 18)

This file tells you exactly which files to edit, in what order.

## Files You Should Edit

1. `common/problem_exercise.py`
2. `augmentations/geometric_exercise.py`
3. `augmentations/color_exercise.py`
4. `augmentations/combined_exercise.py`
5. `augmentations/autoaugment_exercise.py` *(extension — only if you finish Steps 1–4 early)*

## Files You Should NOT Edit

- `augmentations/baseline_aug.py` — provided baseline, do not modify
- `models/simple_cnn.py` — the fixed model architecture, do not modify
- `run_student_models.py` — runner script
- Anything in `solutions/` — reference answers, look only after you've tried

---

## Key Idea for This Session

In every previous session the comparison was **different model architectures**
trained on the same data.  This session flips that: you use the **same model**
(SimpleCNN) trained on **different data pipelines**.

The goal is to observe:
1. **Baseline** shows a large gap between train and val accuracy — overfitting.
2. **Geometric** and **colour** augmentation each reduce that gap independently.
3. **Combined** augmentation produces the best val accuracy overall.

Watch the `training_curves.png` files — the train/val gap is the main story.

---

## Recommended Order

### Step 1 — Problem definition (`common/problem_exercise.py`)

Quick warm-up from Session 16.  Implement `build_problem_definition()` to return
a `ProblemDefinition` with a cross-entropy loss and softmax postprocessor.

**TODO 1 — `loss_fn`**
```python
import torch.nn as nn
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
loss = criterion(logits, labels)
```

**TODO 2 — `postprocess_fn`**
```python
import torch.nn.functional as F
probs = F.softmax(logits, dim=1)
```

**TODO 3** — Return `ProblemDefinition(name=..., loss_fn=..., postprocess_fn=...)`.

Sanity check (run before training):
```python
import torch
from common.problem_exercise import build_problem_definition
prob = build_problem_definition()
loss = prob.loss_fn(torch.randn(4, 10), torch.randint(0, 10, (4,)))
print(loss.shape, loss.item() > 0)   # torch.Size([])  True
probs = prob.postprocess_fn(torch.randn(4, 10))
print(probs.sum(dim=1))              # tensor([1., 1., 1., 1.])
```

This step should take ~5 minutes.

---

### Step 2 — Geometric augmentation (`augmentations/geometric_exercise.py`)

Implement `build_augmentation_policy()` to return an `AugmentationPolicy`
whose `train_transform` applies random flip and random crop.

**TODO 1 — RandomHorizontalFlip**

Flips the image left-to-right with 50% probability:
```python
transforms.RandomHorizontalFlip(p=0.5)
```

**TODO 2 — RandomCrop**

Pads the image by 8 pixels, then randomly crops back to 96×96:
```python
transforms.RandomCrop(96, padding=8)
```

**TODO 3 — Finish the pipeline**

Add `ToTensor()` and `Normalize(STL10_MEAN, STL10_STD)` at the end.
Wrap everything in `transforms.Compose([...])`.

**TODO 4 — Return AugmentationPolicy**
```python
return AugmentationPolicy(name="geometric_aug", train_transform=...)
```

Full pipeline:
```python
transforms.Compose([
    transforms.Resize((96, 96), antialias=True),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomCrop(96, padding=8),
    transforms.ToTensor(),
    transforms.Normalize(STL10_MEAN, STL10_STD),
])
```

Sanity check:
```python
from augmentations.geometric_exercise import build_augmentation_policy
policy = build_augmentation_policy()
print(policy.name)   # geometric_aug
```

This step should take ~10 minutes.

---

### Step 3 — Colour augmentation (`augmentations/color_exercise.py`)

Implement `build_augmentation_policy()` to return an `AugmentationPolicy`
whose `train_transform` applies ColorJitter.

**TODO 1 — RandomHorizontalFlip**

Keep this from Step 2 — it is cheap and always helps:
```python
transforms.RandomHorizontalFlip(p=0.5)
```

**TODO 2 — ColorJitter**

Randomly adjusts brightness, contrast, saturation, and hue:
```python
transforms.ColorJitter(
    brightness=0.4,
    contrast=0.4,
    saturation=0.4,
    hue=0.1,
)
```

**TODO 3 — Finish the pipeline**

Add `ToTensor()` and `Normalize()`.  ColorJitter works on PIL images so it
must come before `ToTensor()`.

**TODO 4 — Return AugmentationPolicy**
```python
return AugmentationPolicy(name="color_aug", train_transform=...)
```

Sanity check:
```python
from augmentations.color_exercise import build_augmentation_policy
policy = build_augmentation_policy()
print(policy.name)   # color_aug
```

This step should take ~10 minutes.

---

### Step 4 — Combined augmentation (`augmentations/combined_exercise.py`)

Implement `build_augmentation_policy()` combining geometric, colour, and
RandomErasing.

**TODO 1 — Geometric transforms** (from Step 2)
```python
transforms.RandomHorizontalFlip(p=0.5)
transforms.RandomCrop(96, padding=8)
```

**TODO 2 — Colour jitter** (from Step 3)
```python
transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)
```

**TODO 3 — ToTensor and Normalize**

These must come before RandomErasing:
```python
transforms.ToTensor()
transforms.Normalize(STL10_MEAN, STL10_STD)
```

**TODO 4 — RandomErasing**

⚠️ This transform works on tensors, NOT PIL images.
It must come AFTER `ToTensor()` and `Normalize()`.

```python
transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3), value=0)
```

**TODO 5 — Return AugmentationPolicy**
```python
return AugmentationPolicy(name="combined_aug", train_transform=...)
```

Full pipeline order (6 steps):
```python
transforms.Compose([
    transforms.Resize((96, 96), antialias=True),
    transforms.RandomHorizontalFlip(p=0.5),    # PIL transform
    transforms.RandomCrop(96, padding=8),       # PIL transform
    transforms.ColorJitter(...),                # PIL transform
    transforms.ToTensor(),                      # PIL → tensor
    transforms.Normalize(STL10_MEAN, STL10_STD),
    transforms.RandomErasing(...),              # tensor transform — LAST
])
```

Sanity check:
```python
from augmentations.combined_exercise import build_augmentation_policy
from PIL import Image
import numpy as np

policy = build_augmentation_policy()
dummy  = Image.fromarray(np.zeros((96, 96, 3), dtype="uint8"))
out    = policy.train_transform(dummy)
print(out.shape)   # torch.Size([3, 96, 96])
```

This step should take ~15 minutes.

---

---

### Extension (if time permits) — AutoAugment (`augmentations/autoaugment_exercise.py`)

All the policies you wrote were designed by hand.  AutoAugment is a policy
that a computer discovered automatically by searching millions of combinations.

**TODO 1 — Add `AutoAugment` to the pipeline**

It goes BEFORE `ToTensor()`, just like ColorJitter:

```python
from torchvision.transforms import AutoAugmentPolicy

transforms.AutoAugment(policy=AutoAugmentPolicy.IMAGENET)
```

**TODO 2 — Return AugmentationPolicy**
```python
return AugmentationPolicy(name="autoaugment", train_transform=...)
```

**TODO 3 — Add it to the runner**

In `run_student_models.py`, uncomment the two marked lines to include it in
the comparison.

**Questions to think about once it runs:**
- Does it beat your `combined_aug`?
- Look at `augmented_samples.png` — AutoAugment uses transforms like
  posterise and solarise that you never considered.  Do they look strange?
- AutoAugment was discovered using ImageNet (1.2M images, 1000 classes).
  Does that explain what you observe on our 1,500-image dataset?

---

## Run Commands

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

Override epochs or batch size:
```bash
python run_student_models.py --epochs 5 --batch-size 64
```

---

## What to Look for in the Results

| File                      | What to compare                                               |
|---------------------------|---------------------------------------------------------------|
| `augmented_samples.png`   | Can you see the augmentation effect in the training images?   |
| `training_curves.png`     | How large is the train–val accuracy gap for each policy?      |
| `policy_comparison.png`   | Which policy achieves the highest val accuracy overall?       |
| `summary.txt`             | Which policy has the smallest `overfit_gap`?                  |

---

## Minimum Success Criteria

- Student pipeline runs without `NotImplementedError`.
- `geometric_aug` has a smaller overfit gap than `baseline_no_aug`.
- `color_aug` has a smaller overfit gap than `baseline_no_aug`.
- `combined_aug` achieves the highest val accuracy of the four policies.

## If You Get Stuck

- Check `augmented_samples.png` — if images look identical to the baseline,
  your transform is not being applied correctly.
- Double-check the order: ColorJitter and RandomCrop must come BEFORE
  `ToTensor()`; RandomErasing must come AFTER.
- Run the sanity-check snippets above before launching full training.
- Reference solutions are in `solutions/` — check them only after you've tried.

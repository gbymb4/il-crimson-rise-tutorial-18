import torch

from common.problem_api import ProblemDefinition


def build_problem_definition() -> ProblemDefinition:
    """
    STUDENT EXERCISE: define the classification objective.

    This is the same task as Session 16 — treat it as a quick warm-up
    to confirm you remember how to set up a loss function and postprocessor
    before moving on to the augmentation exercises.

    -------------------------------------------------------------------------
    Background
    -------------------------------------------------------------------------
    Your model (SimpleCNN) outputs raw *logits*: one number per class,
    shape [B, 10].  You need to define two functions:

    1.  loss_fn(logits, labels) -> scalar tensor
        - `logits`: shape [B, 10]
        - `labels`: integer class indices, shape [B], values in {0, ..., 9}
        - Must return a scalar tensor so that .backward() works.

    2.  postprocess_fn(logits) -> probabilities
        - Converts logits to class probabilities, shape [B, 10].
        - Each row must sum to 1 and all values must be in [0, 1].
        - Used for accuracy calculation and the prediction grid visual.

    -------------------------------------------------------------------------
    TODO 1 — Implement loss_fn
    -------------------------------------------------------------------------
    Use Cross-Entropy loss.  PyTorch's nn.CrossEntropyLoss() accepts raw
    logits directly — no need to apply softmax yourself first.

        import torch.nn as nn
        criterion = nn.CrossEntropyLoss()
        loss = criterion(logits, labels)

    Optional (ties back to Session 8):
        Add label smoothing to reduce overconfidence and improve generalisation:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    -------------------------------------------------------------------------
    TODO 2 — Implement postprocess_fn
    -------------------------------------------------------------------------
    Convert logits to class probabilities using softmax along the class axis.

        import torch.nn.functional as F
        probs = F.softmax(logits, dim=1)

    -------------------------------------------------------------------------
    TODO 3 — Return a ProblemDefinition
    -------------------------------------------------------------------------
    Return ProblemDefinition(name=..., loss_fn=..., postprocess_fn=...).

    Sanity checks:
        loss_fn(torch.randn(4, 10), torch.randint(0, 10, (4,)))
        # should return a scalar tensor with a finite positive value

        postprocess_fn(torch.randn(4, 10)).sum(dim=1)
        # should be all ~1.0
    """
    raise NotImplementedError(
        "Implement build_problem_definition() in common/problem_exercise.py "
        "and remove this exception."
    )

import torch.nn as nn
import torch.nn.functional as F

from common.problem_api import ProblemDefinition


def build_problem_definition() -> ProblemDefinition:
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def loss_fn(logits, labels):
        return criterion(logits, labels)

    def postprocess_fn(logits):
        return F.softmax(logits, dim=1)

    return ProblemDefinition(
        name="CrossEntropyLoss (label_smoothing=0.1) + Softmax",
        loss_fn=loss_fn,
        postprocess_fn=postprocess_fn,
    )

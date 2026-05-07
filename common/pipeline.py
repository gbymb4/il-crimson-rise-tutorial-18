from pathlib import Path
from typing import Callable, Dict

import torch

from common.augmentation_api import AugmentationPolicy
from common.config import SessionConfig
from common.data import create_dataloaders
from common.engine import fit_model, validate_one_epoch
from common.problem_api import ProblemDefinition
from common.seed import set_seed
from common.viz import (
    save_augmented_samples,
    save_comparison_bar,
    save_history_plot,
    save_prediction_grid,
)
from models.simple_cnn import SimpleCNN


AugmentationBuilder = Callable[[], AugmentationPolicy]
ProblemBuilder      = Callable[[], ProblemDefinition]


def run_suite(
    augmentation_builders: Dict[str, AugmentationBuilder],
    problem_builder: ProblemBuilder,
    suite_name: str,
    config: SessionConfig,
) -> Dict[str, Dict]:
    """Train SimpleCNN once per augmentation policy and compare results.

    Each policy gets its own subfolder inside output_dir/suite_name/ containing:
      augmented_samples.png  — what training images look like under this policy
      training_curves.png    — train vs val loss and accuracy over epochs
      predictions.png        — sample val images with predicted labels
      best_model.pth         — saved weights (best val accuracy)

    A summary.txt and policy_comparison.png are written at the suite level.
    """
    set_seed(config.seed)
    output_root = Path(config.output_dir) / suite_name
    output_root.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Dict] = {}

    try:
        problem = problem_builder()
    except NotImplementedError as exc:
        print(f"[pipeline] Problem definition not implemented: {exc}")
        for aug_name in augmentation_builders:
            summary[aug_name] = {"status": "problem_not_implemented"}
        _write_summary(summary, output_root / "summary.txt")
        return summary

    print("=" * 72)
    print(f"Suite:  {suite_name}")
    print(f"Device: {config.device}  |  epochs={config.epochs}  |  batch_size={config.batch_size}")
    print(f"Problem definition: {problem.name}")
    print("=" * 72)

    for aug_name, aug_builder in augmentation_builders.items():
        print(f"\n--- {aug_name} ---")
        aug_dir = output_root / aug_name
        aug_dir.mkdir(parents=True, exist_ok=True)

        try:
            policy = aug_builder()
        except NotImplementedError as exc:
            print(f"  Skipped (not implemented): {exc}")
            summary[aug_name] = {"status": "not_implemented"}
            continue

        train_loader, val_loader = create_dataloaders(
            config, train_transform=policy.train_transform
        )

        # Save a sample of augmented training images before training starts.
        save_augmented_samples(train_loader, policy.name, aug_dir / "augmented_samples.png")

        # Fresh model for every policy so results are directly comparable.
        set_seed(config.seed)
        model = SimpleCNN(num_classes=config.num_classes).to(config.device)

        history = fit_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=config.epochs,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            loss_fn=problem.loss_fn,
            postprocess_fn=problem.postprocess_fn,
            device=config.device,
        )
        final = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            loss_fn=problem.loss_fn,
            postprocess_fn=problem.postprocess_fn,
            device=config.device,
        )

        torch.save(model.state_dict(), aug_dir / "best_model.pth")
        save_history_plot(history, aug_dir / "training_curves.png")
        save_prediction_grid(
            model,
            val_loader,
            config.device,
            aug_dir / "predictions.png",
            postprocess_fn=problem.postprocess_fn,
        )

        val_acc  = float(final["accuracy"])
        val_loss = float(final["loss"])

        # Compute final train accuracy gap to measure overfitting.
        train_acc = history["train_accuracy"][-1]
        gap       = train_acc - val_acc

        summary[aug_name] = {
            "status":       "ok",
            "val_loss":     val_loss,
            "val_accuracy": val_acc,
            "train_accuracy": train_acc,
            "overfit_gap":  gap,
        }
        print(
            f"  Final  val_loss={val_loss:.4f}  |  "
            f"val_accuracy={val_acc:.3f}  ({val_acc * 100:.1f}%)  |  "
            f"overfit_gap={gap:+.3f}"
        )

    _write_summary(summary, output_root / "summary.txt")
    save_comparison_bar(summary, output_root / "policy_comparison.png")
    return summary


def _write_summary(summary: Dict[str, Dict], save_path: Path) -> None:
    lines = ["Augmentation Policy Summary", "-" * 50]
    for aug_name, values in summary.items():
        if values.get("status") != "ok":
            lines.append(f"{aug_name}: NOT IMPLEMENTED")
            continue
        acc  = values["val_accuracy"]
        loss = values["val_loss"]
        gap  = values.get("overfit_gap", float("nan"))
        lines.append(
            f"{aug_name}: val_loss={loss:.4f},  "
            f"val_accuracy={acc:.3f}  ({acc * 100:.1f}%),  "
            f"overfit_gap={gap:+.3f}"
        )
    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

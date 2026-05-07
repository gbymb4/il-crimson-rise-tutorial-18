import argparse

from augmentations.baseline_aug import build_augmentation_policy as build_baseline
from common.config import SessionConfig
from common.pipeline import run_suite
from solutions.color_solution import build_augmentation_policy as build_color
from solutions.combined_solution import build_augmentation_policy as build_combined
from solutions.geometric_solution import build_augmentation_policy as build_geometric
from solutions.problem_solution import build_problem_definition


def parse_args():
    parser = argparse.ArgumentParser(description="Run Session 18 reference augmentation policies.")
    parser.add_argument("--epochs",     type=int, default=10, help="Training epochs per policy.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    return parser.parse_args()


def main():
    args   = parse_args()
    config = SessionConfig(epochs=args.epochs, batch_size=args.batch_size)

    augmentation_builders = {
        "baseline_no_aug":    build_baseline,
        "geometric_solution": build_geometric,
        "color_solution":     build_color,
        "combined_solution":  build_combined,
    }

    summary = run_suite(
        augmentation_builders,
        problem_builder=build_problem_definition,
        suite_name="solution_policies",
        config=config,
    )

    print("\nSummary:")
    for name, values in summary.items():
        if values.get("status") != "ok":
            print(f"  - {name}: NOT IMPLEMENTED")
            continue
        acc = values["val_accuracy"]
        gap = values.get("overfit_gap", float("nan"))
        print(f"  - {name}: val_accuracy={acc:.3f}  ({acc * 100:.1f}%)  overfit_gap={gap:+.3f}")


if __name__ == "__main__":
    main()

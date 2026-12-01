"""Single CLI entry point to verify and evaluate any saved checkpoint on VAL or TEST."""

from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint (or checkpoint_id from results/checkpoints.csv) on VAL or TEST."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to .pt checkpoint file or checkpoint_id in results/checkpoints.csv.",
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["val", "test"],
        help="Dataset split to evaluate.",
    )
    parser.add_argument("--config", default=None, help="Optional YAML config override.")
    parser.add_argument("--data-root", default=None, help="Optional project root containing data/.")
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="Verify checkpoint SHA-256 against results/checkpoints.csv before evaluation.",
    )
    parser.add_argument(
        "--save-cm",
        action="store_true",
        help="Save confusion matrix artifacts for classifier evaluations.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    _ = parse_args(argv)
    raise NotImplementedError(
        "Checkpoint evaluation pipeline will be implemented on branch feat/engine-and-evaluate."
    )


if __name__ == "__main__":
    main()

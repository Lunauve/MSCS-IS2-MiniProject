"""Run M: train the count-only Sungka pit classifier with four-quadrant average pooling."""

import argparse
from pathlib import Path

from train_checker_v5 import main


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="prepared dataset containing pits.csv")
    parser.add_argument("--model", type=Path, help="checkpoint path (default: full-m.keras in the dataset)")
    parser.add_argument("--evaluate-model", type=Path, help="evaluate a saved model on validation and exit")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    main(args.prepared, args.model or args.prepared / "full-m.keras", args.epochs, args.seed,
         augment=True, extra_block=True, baseline=False, quadrant_pooling=True,
         board_metrics=False, evaluate_model=args.evaluate_model)

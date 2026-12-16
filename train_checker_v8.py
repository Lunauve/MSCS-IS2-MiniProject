"""Score saved pit CNNs with test-time augmentation, model averaging and class offsets. No training.

Test-time augmentation averages the 8 rotations and flips of each crop, since the count does not
depend on orientation. Several --model checkpoints are averaged. The class offsets are added to
the log probabilities of 6 and 8 (7 stays at 0); they are fitted on validation for macro-F1 and
frozen before test.

Choose the models and flags on validation only (the default). Add --test once, for the frozen setup.
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from train_checker_v5 import COUNTS, load, macro_f1, report

OFFSETS = np.round(np.arange(-2, 2.01, 0.1), 2)


def dihedral(x):
    """Yield the 8 rotations and flips of a batch of square crops, one at a time."""
    for flipped in (x, x[:, :, ::-1]):
        for k in range(4):
            yield np.ascontiguousarray(np.rot90(flipped, k, axes=(1, 2)))


def predict(models, x, tta):
    outputs = [
        model.predict(view, batch_size=64, verbose=0)
        for model in models
        for view in (dihedral(x) if tta else [x])
    ]
    return np.mean(outputs, axis=0)


def shift(probabilities, offsets):
    logp = np.log(np.maximum(probabilities, 1e-12)) + offsets
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def fit_offsets(probabilities, y):
    logp = np.log(np.maximum(probabilities, 1e-12))
    best = None
    for six, eight in product(OFFSETS, OFFSETS):
        predicted = np.array(COUNTS)[(logp + (six, 0, eight)).argmax(axis=1)]
        # On a tie, keep the smaller offsets.
        key = (macro_f1(y, predicted), -abs(six) - abs(eight))
        if best is None or key > best[0]:
            best = key, np.array([six, 0.0, eight])
    return best[1]


def main(args):
    import keras

    import train_checker_v9  # noqa: F401 (registers run N's density head for loading)

    models =[keras.models.load_model(path, compile=False) for path in args.model]
    splits = ("validation", "test") if args.test else ("validation",)
    data = load(args.prepared, set(splits))
    print("Models:", ", ".join(str(path) for path in args.model))
    print(f"Test-time augmentation: {'8 rotations and flips' if args.tta else 'off'}")

    probabilities = {split: predict(models, data[split][1], args.tta) for split in splits}
    offsets = np.zeros(len(COUNTS))
    if args.offsets:
        rows, _, y = data["validation"]
        p = probabilities["validation"]
        report("Validation without offsets", rows, y, np.array(COUNTS)[p.argmax(axis=1)], p,
               args.board_margin)
        offsets = fit_offsets(p, y)
    print(f"\nLog-probability offsets (6, 7, 8), fitted on validation: {offsets[0]:+.1f}, 0, {offsets[2]:+.1f}")

    for split in splits:
        rows, _, y = data[split]
        p = shift(probabilities[split], offsets)
        cnn = np.array(COUNTS)[p.argmax(axis=1)]
        report(f"{args.name} on {split}", rows, y, cnn, p, args.board_margin)
        output = args.prepared / f"predictions-{split}-{args.name}.csv"
        with output.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "board", "pit", "count", "cnn", "baseline", "p6", "p7", "p8"])
            for row, t, c, q in zip(rows, y, cnn, p):
                writer.writerow([row["image"], row["board"], row["pit"], t, c, "",
                                 *(f"{v:.3f}" for v in q)])
        print(f"Wrote per-pit predictions to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prepared", type=Path, help="prepared dataset containing pits.csv")
    parser.add_argument("--model", type=Path, nargs="+", required=True,
                        help="one or more saved checkpoints; their probabilities are averaged")
    parser.add_argument("--name", default="v8", help="name for the predictions files")
    parser.add_argument("--tta", action="store_true", help="average the 8 rotations and flips of each crop")
    parser.add_argument("--offsets", action="store_true",
                        help="fit log-probability offsets for 6 and 8 on validation")
    parser.add_argument("--test", action="store_true", help="also score test (only for the frozen setup)")
    parser.add_argument("--board-margin", type=float, default=np.log(2))
    args = parser.parse_args()
    if not np.isfinite(args.board_margin) or args.board_margin < 0:
        parser.error("--board-margin must be nonnegative and finite")
    main(args)

"""Score the OpenCV baseline on the pooled split and compare it with the final model (run N + TTA).

The baseline is the one in train_checker_v5.py: grayscale threshold, connected components, and a
minimum blob area, with the threshold, polarity and area chosen by grid search on train and
validation together. It does not depend on the CNN, so no model is loaded here: run N's test
predictions come from the v8 TTA files. The gap in macro-F1 gets a 95% interval by resampling the
held-out board setups (the same bootstrap as runs m and n).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from train_checker_v5 import COUNTS, baseline_counts, fit_baseline, load, macro_f1, report

LIGHTING = ("daylight", "lamp", "dim")


def read_cnn(path, rows):
    with path.open(encoding="utf-8", newline="") as file:
        predicted = {r["image"]: int(r["cnn"]) for r in csv.DictReader(file)}
    return np.array([predicted[row["image"]] for row in rows])


def main(args):
    data = load(args.prepared)
    _, train_x, train_y = data["train"]
    _, val_x, val_y = data["validation"]
    threshold, brighter, min_area = fit_baseline(np.concatenate([train_x, val_x]),
                                                 np.concatenate([train_y, val_y]))
    print("Baseline settings (fitted on train + validation): threshold {}, {} shells, "
          "minimum area {} pixels".format(threshold, "brighter" if brighter else "darker", min_area))
    fit_pred = baseline_counts(np.concatenate([train_x, val_x]), threshold, brighter, min_area)
    fit_true = np.concatenate([train_y, val_y])
    print(f"Train + validation: {(fit_pred == fit_true).sum()}/{len(fit_true)}   "
          f"macro-F1 {macro_f1(fit_true, fit_pred):.3f}")

    rows, x, y = data["test"]
    base = baseline_counts(x, threshold, brighter, min_area)
    report("OpenCV baseline on test", rows, y, base)
    counts = np.bincount(np.clip(base, 0, 30))
    print("Baseline count histogram on test (count: pits):",
          ", ".join(f"{c}: {n}" for c, n in enumerate(counts) if n))

    cnns = {path.stem.removeprefix("predictions-test-"): read_cnn(path, rows) for path in args.cnn}
    lighting = np.array([row["lighting"] for row in rows])
    print("\n== Comparison on test (1 row per method) ==")
    print(f"{'Method':<14}{'Per-pit':>10}{'Macro-F1':>10}" + "".join(f"{l:>10}" for l in LIGHTING)
          + "".join(f"{'recall ' + str(c):>10}" for c in COUNTS))
    for name, predicted in [("baseline", base), *cnns.items()]:
        line = f"{name:<14}{(predicted == y).sum():>6}/{len(y)}{macro_f1(y, predicted):>10.3f}"
        line += "".join(f"{macro_f1(y[lighting == l], predicted[lighting == l]):>10.3f}" for l in LIGHTING)
        line += "".join(f"{(predicted[y == c] == c).mean():>10.2f}" for c in COUNTS)
        print(line)
    cnn_mean = np.mean([macro_f1(y, p) for p in cnns.values()])
    gap = cnn_mean - macro_f1(y, base)
    print(f"Mean CNN macro-F1 {cnn_mean:.3f}, gap over the baseline {gap:+.3f}")

    # Resample whole test setups, scoring every method on the same draw.
    sets = np.array([row["set"] for row in rows])
    unique = np.unique(sets)
    members = [np.flatnonzero(sets == s) for s in unique]
    rng = np.random.default_rng(args.seed)
    gaps = []
    for _ in range(args.draws):
        pick = np.concatenate([members[i] for i in rng.integers(len(unique), size=len(unique))])
        cnn = np.mean([macro_f1(y[pick], p[pick]) for p in cnns.values()])
        gaps.append(cnn - macro_f1(y[pick], base[pick]))
    low, high = np.percentile(gaps, [2.5, 97.5])
    print(f"Resampling the {len(unique)} test setups ({args.draws} draws): 95% CI of the gap "
          f"{low:+.3f} to {high:+.3f}; gap 0 or less in {np.mean(np.array(gaps) <= 0):.2%} of draws")

    output = args.prepared / "predictions-test-baseline.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "board", "pit", "count", "baseline", *cnns])
        for i, row in enumerate(rows):
            writer.writerow([row["image"], row["board"], row["pit"], y[i], base[i],
                             *(p[i] for p in cnns.values())])
    print(f"\nWrote per-pit predictions to {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prepared", type=Path, help="prepared dataset containing pits.csv")
    parser.add_argument("--cnn", type=Path, nargs="+", required=True,
                        help="test predictions of the final model (one file per seed)")
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())

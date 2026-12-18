"""Train and evaluate the sungka setup checker (6, 7 or 8 shells per pit). See docs/proposal/03-proposed-ml-dl-approach.md.

Trains on the output of prepare_dataset.py. Mixed-count boards (Stage 1) are scored per pit;
correct and one-moved-shell boards (Stage 2) are also scored as whole boards.

Version 5 multiplies the eight-shell training weight by 1.25 and reports both board
rules on validation. Use --evaluate-model to compare a saved checkpoint on validation.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# The crops are small (128 or 256 pixels), so OpenCV's threads only add overhead.
cv2.setNumThreads(1)


COUNTS = (6, 7, 8)
CONDITIONS = ("lighting", "overlap", "position")


def load(prepared, splits=None):
    rows = defaultdict(list)
    with (prepared / "pits.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            if splits is None or row["split"] in splits:
                rows[row["split"]].append(row)
    data = {}
    for split, split_rows in rows.items():
        images = np.stack([
            np.asarray(Image.open(prepared / row["image"]).convert("RGB"), dtype=np.float32) / 255
            for row in split_rows
        ])
        counts = np.array([int(row["count"]) for row in split_rows])
        if not set(counts) <= set(COUNTS):
            raise ValueError(f"The {split} split has counts outside 6, 7 and 8")
        data[split] = (split_rows, images, counts)
    return data


def build_model(augment=True, extra_block=False, size=128, fifth_block=False, quadrant_pooling=False):
    import keras
    from keras import layers

    # The count does not depend on orientation, small shifts, or lighting.
    augmentation = [
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.5, fill_mode="constant"),
        layers.RandomTranslation(0.05, 0.05, fill_mode="constant"),
        layers.RandomBrightness(0.2, value_range=(0, 1)),
        layers.RandomContrast(0.2, value_range=(0, 1)),
    ] if augment else []
    # Two convolutions per block let each block see a whole shell edge before pooling.
    # Batch normalization keeps the training loss from sitting at ln 3 for dozens of epochs.
    def block(filters):
        return [
            layer
            for _ in range(2)
            for layer in (
                layers.Conv2D(filters, 3, padding="same", use_bias=False),
                layers.BatchNormalization(),
                layers.Activation("relu"),
            )
        ]

    filters = (16, 32, 64, 128) if extra_block or fifth_block else (16, 32, 64)
    if fifth_block:
        filters += (128,)
    stages = []
    for i, f in enumerate(filters):
        if i:
            stages.append(layers.MaxPooling2D(2))
        stages.extend(block(f))
    if quadrant_pooling:
        side = size // (2 ** (len(filters) - 1))
        if side < 2 or side % 2:
            raise ValueError("Quadrant pooling requires an even final feature map size")
        pooling = [layers.AveragePooling2D(side // 2, name="quadrant_averages"), layers.Flatten()]
    else:
        pooling = [layers.GlobalAveragePooling2D()]
    return keras.Sequential([
        keras.Input((size, size, 3)),
        *augmentation,
        *stages,
        *pooling,
        layers.Dense(len(COUNTS), activation="softmax"),
    ])


def macro_f1(true, predicted):
    scores = []
    for count in COUNTS:
        tp = np.sum((predicted == count) & (true == count))
        wrong = np.sum((predicted == count) != (true == count))
        scores.append(2 * tp / (2 * tp + wrong) if tp + wrong else 0.0)
    return float(np.mean(scores))


def decide(counts):
    """Apply the one-moved-shell decision rules to {pit: count}.

    Returns ("correct", []), ("move", [from_pit, to_pit]) or ("unsupported", unusual_pits).
    """
    unusual = [pit for pit, count in counts.items() if count != 7]
    sixes = [pit for pit in unusual if counts[pit] == 6]
    eights = [pit for pit in unusual if counts[pit] == 8]
    if not unusual:
        return "correct", []
    if len(unusual) == 2 and len(sixes) == 1 and len(eights) == 1:
        return "move", [eights[0], sixes[0]]
    return "unsupported", unusual


def message(decision, pits):
    if decision == "correct":
        return "Setup looks correct."
    if decision == "move":
        return f"Move one shell from {pits[0]} to {pits[1]}."
    return ("Outside the supported case (one shell moved). Please recount by hand: "
            + ", ".join(pits))


def decide_probabilities(pits, margin):
    """Rank all-sevens and distinct 8-to-6 moves by summed log probabilities."""
    names = list(pits)
    logp = np.log(np.maximum(np.asarray(list(pits.values()), dtype=float), 1e-12))
    # Subtract the all-seven log score. Only the two changed pits affect a move.
    relative = logp - logp[:, 1:2]
    moves = relative[:, 2, None] + relative[:, 0]
    np.fill_diagonal(moves, -np.inf)
    scores = np.append(moves.ravel(), 0.0)
    runner, winner = np.argsort(scores)[-2:]
    # Strong evidence for several unusual pits should still trigger a recount.
    # The gap to the unrestricted best assignment measures that conflicting evidence.
    if (scores[winner] - scores[runner] <= margin
            or relative.max(axis=1).sum() - scores[winner] > margin):
        return "unsupported", names
    if winner == moves.size:
        return "correct", []
    source, target = np.unravel_index(winner, moves.shape)
    return "move", [names[source], names[target]]


def baseline_counts(images, threshold, brighter, min_area):
    counts = []
    for image in images:
        gray = cv2.cvtColor((image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        foreground = gray > threshold if brighter else gray < threshold
        foreground &= image.sum(axis=2) > 0  # ignore the black padding
        _, _, stats, _ = cv2.connectedComponentsWithStats(foreground.astype(np.uint8))
        counts.append(int((stats[1:, cv2.CC_STAT_AREA] >= min_area).sum()))
    return np.array(counts)


def fit_baseline(images, counts):
    best = None
    for threshold in range(10, 250, 10):
        for brighter in (True, False):
            for min_area in (10, 20, 40, 80, 160, 320):
                accuracy = (baseline_counts(images, threshold, brighter, min_area) == counts).mean()
                if best is None or accuracy > best[0]:
                    best = (accuracy, threshold, brighter, min_area)
    return best[1:]


def report(name, rows, true, predicted, probabilities=None, margin=np.log(2), board_metrics=True):
    n = len(true)
    print(f"\n== {name} ==")
    print(f"Per-pit accuracy: {(predicted == true).sum()}/{n}   macro-F1 {macro_f1(true, predicted):.3f}")

    columns = ["<6", "6", "7", "8", ">8"]
    bucket = np.clip(predicted, 5, 9) - 5
    print("Confusion matrix (rows: true count, columns: predicted count)")
    print("true " + "".join(f"{c:>5}" for c in columns))
    for count in COUNTS:
        cells = np.bincount(bucket[true == count], minlength=5)
        print(f"{count:>4} " + "".join(f"{v:>5}" for v in cells))
    for count in COUNTS:
        pits = true == count
        if pits.any():
            print(f"  true {count}: {(predicted[pits] == count).sum()}/{pits.sum()} correct")

    for condition in CONDITIONS:
        values = sorted({row.get(condition) for row in rows} - {None, ""})
        if len(values) > 1:
            print(f"By {condition}:")
            for value in values:
                pits = np.array([row.get(condition) == value for row in rows])
                print(f"  {value:<12} {(predicted[pits] == true[pits]).sum()}/{pits.sum()}")

    if not board_metrics:
        return
    print("Board rule: per-pit counts")
    report_boards(rows, true, predicted, decide)
    if probabilities is not None:
        print(f"Board rule: probability comparison (log margin {margin:.3f})")
        report_boards(rows, true, probabilities, lambda pits: decide_probabilities(pits, margin))


def report_boards(rows, true, predicted, board_rule):
    boards = defaultdict(dict)
    for row, t, p in zip(rows, true, predicted):
        if row["pit"] != "P":
            boards[row["board"]][row["pit"]] = (t, p)
    boards = {b: pits for b, pits in boards.items() if len(pits) == 14}
    if not boards:
        return
    moved = successes = correct_boards = alarms = unsupported = scored = 0
    for pits in boards.values():
        truth = decide({pit: t for pit, (t, _) in pits.items()})
        if truth[0] == "unsupported":
            continue  # mixed-count feasibility board: scored per pit only
        scored += 1
        guess = board_rule({pit: p for pit, (_, p) in pits.items()})
        unsupported += guess[0] == "unsupported"
        if truth[0] == "correct":
            correct_boards += 1
            alarms += guess[0] != "correct"
        else:
            moved += 1
            successes += guess == truth
    if scored:
        print(f"Successful correction rate: {successes}/{moved}")
        print(f"False-alarm rate: {alarms}/{correct_boards}")
        print(f"Unsupported-pattern rate: {unsupported}/{scored}")


def evaluate_cnn(model, split, data, margin, board_metrics=True):
    rows, x, y = data[split]
    probabilities = model.predict(x, verbose=0)
    cnn = np.array(COUNTS)[probabilities.argmax(axis=1)]
    report(f"CNN on {split}", rows, y, cnn, probabilities, margin, board_metrics)
    return cnn, probabilities


def main(prepared, model_path, epochs, seed, augment, extra_block, baseline=True,
         fifth_block=False, eight_weight=1.25, margin=np.log(2), evaluate_model=None,
         quadrant_pooling=False, board_metrics=True, build=build_model):
    import keras

    class KeepBestMacroF1(keras.callbacks.Callback):
        def __init__(self, x, y):
            super().__init__()
            self.x, self.y, self.best = x, y, -1.0

        def on_epoch_end(self, epoch, logs=None):
            predicted = np.array(COUNTS)[self.model.predict(self.x, verbose=0).argmax(axis=1)]
            score = macro_f1(self.y, predicted)
            print(f"epoch {epoch + 1}: validation macro-F1 {score:.3f}")
            if score > self.best:
                self.best = score
                self.model.save(model_path)

    keras.utils.set_random_seed(seed)
    if evaluate_model is not None:
        model = keras.models.load_model(evaluate_model, compile=False)
        evaluate_cnn(model, "validation", load(prepared, {"validation"}), margin, board_metrics)
        return
    data = load(prepared)
    if "train" not in data or "validation" not in data:
        raise ValueError("The prepared dataset needs train and validation sessions")
    _, train_x, train_y = data["train"]
    _, val_x, val_y = data["validation"]
    train_classes = np.searchsorted(COUNTS, train_y)
    frequency = np.bincount(train_classes, minlength=len(COUNTS))
    if not frequency.all():
        raise ValueError("Training needs examples of 6, 7 and 8 shells")
    class_weight = {i: len(train_y) / (len(COUNTS) * f) for i, f in enumerate(frequency)}
    class_weight[COUNTS.index(8)] *= eight_weight
    print(f"Eight-shell training weight multiplier: {eight_weight:g}")
    print("Training pits per class:", dict(zip(COUNTS, frequency.tolist())))

    # The input size follows the crops (128 up to run f, 256 from run g).
    model = build(augment, extra_block, train_x.shape[1], fifth_block, quadrant_pooling)
    # Cosine decay: the rate falls smoothly from 0.001 to 0.00001 over all epochs, so the late
    # epochs take small steps and the model settles instead of jumping between good and bad epochs.
    steps = epochs * int(np.ceil(len(train_y) / 32))
    schedule = keras.optimizers.schedules.CosineDecay(1e-3, decay_steps=steps, alpha=0.01)
    model.compile(optimizer=keras.optimizers.Adam(schedule), loss="sparse_categorical_crossentropy")
    model.fit(
        train_x, train_classes,
        epochs=epochs, batch_size=32, verbose=2,
        class_weight=class_weight,
        callbacks=[KeepBestMacroF1(val_x, val_y)],
    )
    model = keras.models.load_model(model_path)
    print(f"Saved the best epoch to {model_path}")
    val_cnn, val_probabilities = evaluate_cnn(model, "validation", data, margin, board_metrics)

    if baseline:
        settings = fit_baseline(np.concatenate([train_x, val_x]), np.concatenate([train_y, val_y]))
        print("Baseline settings: threshold {}, {} shells, minimum area {} pixels".format(
            settings[0], "brighter" if settings[1] else "darker", settings[2]))

    split = "test" if "test" in data else "validation"
    if split == "validation":
        print("\nNo test session yet, so these results use the validation sessions.")
    rows, x, y = data[split]
    if split == "validation":
        cnn, probabilities = val_cnn, val_probabilities
    else:
        cnn, probabilities = evaluate_cnn(model, split, data, margin, board_metrics)
    if baseline:
        base = baseline_counts(x, *settings)
        report(f"OpenCV baseline on {split}", rows, y, base, board_metrics=board_metrics)
    else:
        # Leave the full run's predictions file (with the baseline column) alone.
        base = [""] * len(y)
    output = prepared / f"predictions-{split}-{model_path.stem}.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "board", "pit", "count", "cnn", "baseline", "p6", "p7", "p8"])
        for row, t, c, b, p in zip(rows, y, cnn, base, probabilities):
            writer.writerow([row["image"], row["board"], row["pit"], t, c, b,
                             *(f"{v:.3f}" for v in p)])
    print(f"\nWrote per-pit predictions to {output}. Review the rows where count and cnn differ.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prepared", type=Path, help="output directory of prepare_dataset.py")
    parser.add_argument("--model", type=Path, default=Path("sungka-checker-v5.keras"))
    parser.add_argument("--evaluate-model", type=Path, help="score a saved CNN on validation and exit")
    parser.add_argument("--eight-weight", type=float, default=1.25,
                        help="multiplier on the frequency-balanced weight for 8 (Run J used 1.0)")
    parser.add_argument("--board-margin", type=float, default=np.log(2),
                        help="log-score margin for ambiguous or conflicting board evidence (default ln 2)")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-augment", dest="augment", action="store_false",
                        help="train without flips, rotations, shifts and brightness changes")
    parser.add_argument("--extra-block", action="store_true",
                        help="add a fourth block (128 filters)")
    parser.add_argument("--fifth-block", action="store_true",
                        help="use five convolutional blocks for Run H (includes the fourth block)")
    parser.add_argument("--skip-baseline", dest="baseline", action="store_false",
                        help="leave out the OpenCV baseline (for tuning runs; run it for the final model)")
    args = parser.parse_args()
    if not np.isfinite(args.eight_weight) or args.eight_weight <= 0:
        parser.error("--eight-weight must be positive and finite")
    if not np.isfinite(args.board_margin) or args.board_margin < 0:
        parser.error("--board-margin must be nonnegative and finite")
    main(args.prepared, args.model, args.epochs, args.seed, args.augment, args.extra_block,
         args.baseline, fifth_block=args.fifth_block, eight_weight=args.eight_weight,
         margin=args.board_margin, evaluate_model=args.evaluate_model)

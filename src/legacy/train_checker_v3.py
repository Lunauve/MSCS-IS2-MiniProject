"""Train and evaluate the sungka setup checker (6, 7 or 8 shells per pit). See docs/proposal/03-proposed-ml-dl-approach.md.

Trains on the output of prepare_dataset.py. Mixed-count boards (Stage 1) are scored per pit;
correct and one-moved-shell boards (Stage 2) are also scored as whole boards.

Version 2 (run d, 2026-12-12). A copy of train_checker.py with one change: every block has two
convolutions, each followed by batch normalization (conv -> batch norm -> ReLU). Everything else
(augmentation, flags, class weights, best-epoch saving, reports) is the same, so train_checker.py
still reproduces the earlier runs.

Version 3 (run e, 2026-12-12). A copy of train_checker_v2.py with one change: a cosine
learning-rate schedule. The learning rate starts at Adam's default (0.001) and falls smoothly to
0.00001 by the last epoch. The model is the same as version 2. (The first version of this file
halved the rate when the training loss stalled, but the loss kept falling slowly, so it never cut.)

--skip-baseline (2026-12-14) leaves out the OpenCV baseline for tuning runs. The baseline does not
depend on the CNN, so it only changes with the data or split (full-s01-s04: 141/1400, macro-F1
0.149). Run it without the flag for the final model.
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


def load(prepared):
    rows = defaultdict(list)
    with (prepared / "pits.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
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


def build_model(augment=True, extra_block=False, size=128):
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

    filters = (16, 32, 64, 128) if extra_block else (16, 32, 64)
    stages = []
    for i, f in enumerate(filters):
        if i:
            stages.append(layers.MaxPooling2D(2))
        stages.extend(block(f))
    return keras.Sequential([
        keras.Input((size, size, 3)),
        *augmentation,
        *stages,
        layers.GlobalAveragePooling2D(),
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


def report(name, rows, true, predicted):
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
        guess = decide({pit: p for pit, (_, p) in pits.items()})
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


def main(prepared, model_path, epochs, seed, augment, extra_block, baseline=True):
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
    print("Training pits per class:", dict(zip(COUNTS, frequency.tolist())))

    # The input size follows the crops (128 up to run f, 256 from run g).
    model = build_model(augment, extra_block, train_x.shape[1])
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

    if baseline:
        settings = fit_baseline(np.concatenate([train_x, val_x]), np.concatenate([train_y, val_y]))
        print("Baseline settings: threshold {}, {} shells, minimum area {} pixels".format(
            settings[0], "brighter" if settings[1] else "darker", settings[2]))

    split = "test" if "test" in data else "validation"
    if split == "validation":
        print("\nNo test session yet, so these results use the validation sessions.")
    rows, x, y = data[split]
    probabilities = model.predict(x, verbose=0)
    cnn = np.array(COUNTS)[probabilities.argmax(axis=1)]
    report(f"CNN on {split}", rows, y, cnn)
    if baseline:
        base = baseline_counts(x, *settings)
        report(f"OpenCV baseline on {split}", rows, y, base)
        output = prepared / f"predictions-{split}.csv"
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
    parser.add_argument("--model", type=Path, default=Path("sungka-checker-v3.keras"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-augment", dest="augment", action="store_false",
                        help="train without flips, rotations, shifts and brightness changes")
    parser.add_argument("--extra-block", action="store_true",
                        help="add a fourth block (128 filters)")
    parser.add_argument("--skip-baseline", dest="baseline", action="store_false",
                        help="leave out the OpenCV baseline (for tuning runs; run it for the final model)")
    args = parser.parse_args()
    main(args.prepared, args.model, args.epochs, args.seed, args.augment, args.extra_block,
         args.baseline)

"""Train a pit CNN with an auxiliary within-board shell localization objective.

Uses the v5 crop model and reports its two board rules alongside the v6 rule.
Thresholds are fitted to validation setups and frozen before test evaluation.
"""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from train_checker_v5 import (
    COUNTS, baseline_counts, build_model, fit_baseline, load, macro_f1, report,
)


def supported_boards(rows, counts):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row["pit"] != "P":
            groups[row["board"]].append(i)
    boards = []
    for board, indices in groups.items():
        if len(indices) != 14 or len({rows[i]["pit"] for i in indices}) != 14:
            continue
        labels = counts[indices]
        six, eight = np.flatnonzero(labels == 6), np.flatnonzero(labels == 8)
        if len(six) == len(eight) == 1:
            move = (int(eight[0]), int(six[0]))
        elif np.all(labels == 7):
            move = None
        else:
            continue
        setup = rows[indices[0]].get("set") or board.rsplit("-", 1)[0]
        boards.append((setup, indices, move))
    return boards


def score_boards(boards, probabilities):
    scored = []
    for setup, indices, truth in boards:
        logp = np.log(np.maximum(probabilities[indices].astype(float), 1e-12))
        relative = logp - logp[:, 1:2]
        pairs = relative[:, 2, None] + relative[:, 0]
        np.fill_diagonal(pairs, -np.inf)
        runner, best = np.argsort(pairs, axis=None)[-2:]
        score = pairs.flat[best]
        conflict = relative.max(axis=1).sum() - max(0, score)
        scored.append((setup, truth, np.unravel_index(best, pairs.shape),
                       score, score - pairs.flat[runner], conflict))
    return scored


def outcome(board, thresholds, margin):
    _, truth, pair, score, gap, conflict = board
    accept, move = thresholds
    if conflict <= margin:
        if score < accept:
            return "accepted" if truth is None else "missed move"
        if score > move and gap > margin:
            return "exact move" if truth == pair else "wrong instruction"
    return "recount"


def fit_thresholds(scored, margin):
    # Give each setup equal weight within its board type. Reward a correct decision,
    # penalize a wrong instruction or missed move, and give a recount zero credit.
    sizes = Counter((b[0], b[1] is None) for b in scored)
    types = Counter(kind for _, kind in sizes)
    if len(types) < 2:
        raise ValueError("Threshold fitting needs correct and moved validation setups")
    weights = [1 / (sizes[b[0], b[1] is None] * types[b[1] is None]) for b in scored]
    utility = {"accepted": 1, "exact move": 1, "wrong instruction": -1,
               "missed move": -1, "recount": 0}
    # Prefer conservative decisions in a tie. The small fixed grid limits fitting
    # flexibility on the small number of independent validation setups.
    candidates = [(a, m) for a, m in product((-1., 0., 1., 2.), (4., 3., 2., 1.)) if a < m]
    def objective(candidate):
        return round(sum(w * utility[outcome(b, candidate, margin)]
                         for w, b in zip(weights, scored)), 10)
    return max(candidates, key=objective)


def board_report(scored, decisions):
    moved = [b for b in scored if b[1] is not None]
    hits = [b for b in moved if b[1] == b[2]]
    print(f"Top-ranked exact pairs: {len(hits)}/{len(moved)} photos; "
          f"{len({b[0] for b in hits})}/{len({b[0] for b in moved})} setups with a hit")
    for correct, label in ((True, "Correct boards"), (False, "Moved boards")):
        results = Counter(d for b, d in zip(scored, decisions) if (b[1] is None) == correct)
        print(f"{label} ({sum(results.values())}): {dict(results)}")


def train(args, data):
    import keras
    import tensorflow as tf

    rows, images, counts = data["train"]
    val_rows, val_x, val_y = data["validation"]
    moved = [b for b in supported_boards(rows, counts) if b[2] is not None]
    validation = supported_boards(val_rows, val_y)
    labels = np.searchsorted(COUNTS, counts)
    freq = np.bincount(labels, minlength=3)
    if not freq.all() or (args.rank_weight and not moved):
        raise ValueError("Ranking training needs all three counts and complete moved training boards")
    weights = len(counts) / (3 * freq)
    weights[2] *= args.eight_weight
    class_weights = tf.constant(weights, tf.float32)
    model = build_model(not args.no_augment, args.extra_block, images.shape[1], args.fifth_block)
    steps = (len(rows) + 31) // 32
    schedule = keras.optimizers.schedules.CosineDecay(.001, args.epochs * steps, alpha=.01)
    optimizer = keras.optimizers.Adam(schedule)
    board_indices = np.array([b[1] for b in moved], dtype=int)
    endpoints = np.array([b[2] for b in moved], dtype=np.int32)

    @tf.function(reduce_retracing=True)
    def step(x, y, board_x, endpoints_y):
        with tf.GradientTape() as tape:
            # A single forward pass keeps batch normalization updates consistent.
            inputs = tf.concat([x, board_x], axis=0) if args.rank_weight else x
            probs = model(inputs, training=True)
            pit_loss = keras.losses.sparse_categorical_crossentropy(y, probs[:tf.shape(y)[0]])
            loss = tf.reduce_mean(pit_loss * tf.gather(class_weights, y))
            if args.rank_weight:
                logp = tf.math.log(tf.maximum(probs[-14:], 1e-12))
                logits = tf.stack([logp[:, 2] - logp[:, 1], logp[:, 0] - logp[:, 1]])
                ranking = tf.nn.sparse_softmax_cross_entropy_with_logits(
                    labels=endpoints_y, logits=logits)
                loss += args.rank_weight * tf.reduce_mean(ranking)
        optimizer.apply_gradients(zip(tape.gradient(loss, model.trainable_variables),
                                      model.trainable_variables))
        return loss

    rng = np.random.default_rng(args.seed)
    best = (-1, -1.)
    print(f"Moved training photos: {len(moved)}; rank weight {args.rank_weight:g}; "
          f"eight-shell multiplier {args.eight_weight:g}", flush=True)
    for epoch in range(args.epochs):
        order = rng.permutation(len(labels))
        losses = []
        for start in range(0, len(rows), 32):
            batch = order[start:start + 32]
            if args.rank_weight:
                k = rng.integers(len(moved))
                board_x, target = images[board_indices[k]], endpoints[k]
            else:
                board_x, target = images[:0], np.zeros(2, dtype=np.int32)
            losses.append(step(images[batch], labels[batch], board_x, target))
        probabilities = model.predict(val_x, verbose=0)
        f1 = macro_f1(val_y, np.array(COUNTS)[probabilities.argmax(axis=1)])
        scored = score_boards(validation, probabilities)
        hits = sum(b[1] == b[2] for b in scored)
        print(f"Epoch {epoch+1}/{args.epochs}: loss {np.mean(losses):.4f}, "
              f"validation exact top pairs {hits}/{sum(b[1] is not None for b in scored)}, "
              f"macro-F1 {f1:.3f}", flush=True)
        if (hits, f1) > best:
            best = (hits, f1)
            model.save(args.model)
    return keras.models.load_model(args.model, compile=False)


def main(args):
    import keras

    keras.utils.set_random_seed(args.seed)
    data = load(args.prepared, {"validation"} if args.evaluate_model else None)
    if args.evaluate_model:
        model = keras.models.load_model(args.evaluate_model, compile=False)
    else:
        model = train(args, data)
    for split in ("validation", "test"):
        if split not in data:
            continue
        rows, x, y = data[split]
        p = model.predict(x, verbose=0)
        cnn = np.array(COUNTS)[p.argmax(axis=1)]
        report(f"CNN on {split}", rows, y, cnn, p, args.board_margin)
        scored = score_boards(supported_boards(rows, y), p)
        if split == "validation":
            thresholds = fit_thresholds(scored, args.board_margin)
            setups = {b[0] for b in scored}
            if all(len({b[0] for b in scored if (b[1] is None) == kind}) >= 2
                   for kind in (True, False)):
                held_out = {s: fit_thresholds([b for b in scored if b[0] != s], args.board_margin)
                            for s in setups}
                print("V6 validation decisions with each setup held out of threshold fitting")
                board_report(scored, [outcome(b, held_out[b[0]], args.board_margin) for b in scored])
            else:
                print("Too few setups for leave-one-setup-out threshold evaluation")
        print(f"V6 {split} using all-validation thresholds: accept below {thresholds[0]:g}, "
              f"move above {thresholds[1]:g}, log margin {args.board_margin:g}")
        board_report(scored, [outcome(b, thresholds, args.board_margin) for b in scored])
        if args.evaluate_model or (split == "validation" and "test" in data):
            continue
        base = [""] * len(y)
        if not args.skip_baseline:
            _, train_x, train_y = data["train"]
            settings = fit_baseline(train_x, train_y)
            base = baseline_counts(x, *settings)
            report(f"OpenCV baseline on {split}", rows, y, base)
        path = args.prepared / f"predictions-{split}-{args.model.stem}.csv"
        with path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["image", "board", "pit", "count", "cnn", "baseline", "p6", "p7", "p8"])
            for row, t, c, b, prob in zip(rows, y, cnn, base, p):
                writer.writerow([row["image"], row["board"], row["pit"], t, c, b, *prob])
        print(f"Wrote {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--model", type=Path, default=Path("sungka-checker-v6.keras"))
    parser.add_argument("--evaluate-model", type=Path, help="evaluate a saved checkpoint on validation")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rank-weight", type=float, default=.25, help="auxiliary loss weight (0 disables)")
    parser.add_argument("--eight-weight", type=float, default=1.25)
    parser.add_argument("--board-margin", type=float, default=np.log(2))
    parser.add_argument("--extra-block", action="store_true", help="use Run K's fourth convolution block")
    parser.add_argument("--fifth-block", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()
    if not all(np.isfinite([args.rank_weight, args.eight_weight, args.board_margin])) or (
            args.rank_weight < 0 or args.eight_weight <= 0 or args.board_margin < 0 or args.epochs < 1):
        parser.error("invalid epochs, loss weight or board margin")
    main(args)

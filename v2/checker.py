"""Train, evaluate, and run a four-square chess setup checker."""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np


SQUARES = {"d1": (7, 3), "e1": (7, 4), "d8": (0, 3), "e8": (0, 4)}
CLASSES = ("queen", "king", "empty")
EXPECTED = dict(zip(SQUARES, ("queen", "king", "queen", "king")))
def gradient_features(gray):
    dy, dx = np.gradient(gray.astype(np.float32))
    bins = (np.arctan2(dy, dx) % np.pi * (9 / np.pi)).astype(int) % 9
    magnitude = np.hypot(dx, dy)
    cells = np.arange(64) // 8
    index = (cells[:, None] * 8 + cells) * 9 + bins
    hist = np.bincount(index.ravel(), weights=magnitude.ravel(), minlength=576)
    return hist / max(np.linalg.norm(hist), 1.0)


def predict(centers, features):
    distances = np.linalg.norm(features[:, None, :] - centers[None, :, :], axis=2)
    return distances.argmin(axis=1)


def extract(path):
    board = cv2.imread(str(path))
    if board is None:
        raise ValueError(f"Cannot read image {path}")
    height, width = board.shape[:2]
    if min(height, width) < 256 or not 0.9 <= width / height <= 1.1:
        raise ValueError("Crop to the square playing area, at least 256 pixels per side.")
    features = []
    for row, col in SQUARES.values():
        tile = board[row*height//8:(row+1)*height//8, col*width//8:(col+1)*width//8]
        gray = cv2.cvtColor(cv2.resize(tile, (64, 64)), cv2.COLOR_BGR2GRAY)
        features.append(gradient_features(gray))
    return np.array(features, dtype=np.float32)


def feedback(labels):
    messages = []
    for rank, side in (("1", "White"), ("8", "Black")):
        d, e = "d" + rank, "e" + rank
        if labels[d] == "king" and labels[e] == "queen":
            messages.append(f"Swap the pieces on {d} and {e}.")
            continue
        for square in (d, e):
            if labels[square] != EXPECTED[square]:
                messages.append(f"Place the {side.lower()} {EXPECTED[square]} on {square}.")
    return messages or ["The four king and queen squares are correct."]


def read_dataset(manifest):
    parts = {"train": [], "test": []}
    sessions, images = {}, set()
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image", "session", "split", *SQUARES}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(required)))
        for row in reader:
            split, session = row["split"], row["session"]
            path = (manifest.parent / row["image"]).resolve()
            if split not in parts or not session or sessions.setdefault(session, split) != split:
                raise ValueError(f"Invalid split or overlapping session on row {reader.line_num}")
            if path in images:
                raise ValueError(f"Repeated image on row {reader.line_num}")
            images.add(path)
            labels = [CLASSES.index(row[square]) for square in SQUARES]
            parts[split].append((extract(path), labels))
    if not all(parts.values()):
        raise ValueError("Include training and held-out test sessions.")
    return parts


def train(manifest, destination):
    parts = read_dataset(manifest)
    features, targets = zip(*parts["train"])
    y = np.concatenate(targets).astype(np.int32)
    if set(y) != set(range(len(CLASSES))):
        raise ValueError("Training must include queen, king, and empty.")
    x_train = np.vstack(features)
    centers = np.stack([x_train[y == index].mean(axis=0) for index in range(len(CLASSES))])
    confusion = np.zeros((3, 3), dtype=int)
    exact = correct_boards = alarms = baseline_hits = 0
    expected = [CLASSES.index(value) for value in EXPECTED.values()]
    for x, truth in parts["test"]:
        predicted = predict(centers, x)
        np.add.at(confusion, (truth, predicted), 1)
        exact += int(np.array_equal(predicted, truth))
        baseline_hits += np.count_nonzero(np.equal(expected, truth))
        if truth == expected:
            correct_boards += 1
            alarms += int(not np.array_equal(predicted, truth))
    with destination.open("wb") as output:
        np.save(output, centers)
    print("Test confusion matrix (rows actual, columns predicted: queen, king, empty)")
    print(confusion)
    print(f"Square accuracy: {confusion.trace()}/{confusion.sum()}")
    print(f"Always-assume-starting-position baseline: {baseline_hits}/{confusion.sum()}")
    print(f"All four squares correct: {exact}/{len(parts['test'])}")
    print(f"False alarms on correct setups: {alarms}/{correct_boards}" if correct_boards
          else "False alarms: unavailable (no correct setups in test session)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("manifest", type=Path)
    checking = commands.add_parser("check")
    checking.add_argument("photo", type=Path)
    for command in (training, checking):
        command.add_argument("--model", type=Path, default=Path("chess-model.npy"))
    args = parser.parse_args()
    if args.command == "train":
        train(args.manifest, args.model)
    else:
        if not args.model.is_file():
            raise ValueError("Train a model first or supply its path with --model.")
        centers = np.load(args.model, allow_pickle=False)
        predicted = predict(centers, extract(args.photo))
        labels = dict(zip(SQUARES, (CLASSES[int(i)] for i in predicted)))
        for square, label in labels.items():
            print(f"{square}: {label}")
        print(*feedback(labels), sep="\n")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, cv2.error) as error:
        sys.exit(str(error))

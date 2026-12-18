"""Show where run N's counting head puts its shells (train_checker_v9.py).

For each pit, the 16x16 density map is averaged over the 8 rotations and flips (each map turned
back first), so its sum is the test-time-augmented count c. Writes:
  - counts-<split>-<model>.csv in the dataset folder: c and the predicted count for every pit;
  - a figure of example pits (crop | density overlay), by outcome, for the progress report;
and prints how c spreads for each true count.
"""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from train_checker_v5 import COUNTS, load

ROWS = (  # (label, true count, predicted count, overlap or None)
    ("6, right", 6, 6, None),
    ("7, right", 7, 7, None),
    ("8, right", 8, 8, None),
    ("Stacked, right", None, None, "stacked"),
    ("8 called 7", 8, 7, None),
    ("7 called 6", 7, 6, None),
    ("7 called 8", 7, 8, None),
)
TILE, LABEL, CAPTION = 160, 150, 22


def density_with_tta(model, x):
    import keras

    density = keras.Model(model.inputs, model.get_layer("density").output)
    total = 0
    for flip in (False, True):
        flipped = x[:, :, ::-1] if flip else x
        for k in range(4):
            maps = density.predict(np.ascontiguousarray(np.rot90(flipped, k, axes=(1, 2))),
                                   batch_size=64, verbose=0)[..., 0]
            maps = np.rot90(maps, -k, axes=(1, 2))
            total = total + (maps[:, :, ::-1] if flip else maps)
    return total / 8


def font(size):
    for name in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def overlay(crop, cells, vmax):
    image = (crop * 255).astype(np.uint8)
    heat = cv2.resize(np.clip(cells / vmax, 0, 1), image.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_INFERNO),
                          cv2.COLOR_BGR2RGB)
    alpha = 0.85 * heat[..., None]
    return (image * (1 - alpha) + colour * alpha).astype(np.uint8)


def figure(rows, x, y, predicted, c, maps, per_row, seed, path):
    rng = np.random.default_rng(seed)
    vmax = np.percentile(maps, 99.5)
    block = x.shape[1] // maps.shape[1]
    width = LABEL + per_row * 2 * TILE
    height = len(ROWS) * (TILE + CAPTION) + 40
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    big, small = font(17), font(14)
    overlap = np.array([row.get("overlap", "") for row in rows])
    for r, (label, true, guess, kind) in enumerate(ROWS):
        if kind:
            pool = np.flatnonzero((overlap == kind) & (predicted == y))
        else:
            pool = np.flatnonzero((y == true) & (predicted == guess))
        chosen = rng.choice(pool, min(per_row, len(pool)), replace=False) if len(pool) else []
        top = r * (TILE + CAPTION)
        draw.text((10, top + TILE // 2 - 10), label, fill="black", font=big)
        draw.text((10, top + TILE // 2 + 12), f"{len(pool)} pits", fill="gray", font=small)
        for i, j in enumerate(chosen):
            left = LABEL + i * 2 * TILE
            crop = cv2.resize((x[j] * 255).astype(np.uint8), (TILE, TILE))
            sheet.paste(Image.fromarray(crop), (left, top))
            sheet.paste(Image.fromarray(cv2.resize(overlay(x[j], maps[j], vmax), (TILE, TILE))),
                        (left + TILE, top))
            colour = "darkgreen" if predicted[j] == y[j] else "firebrick"
            draw.text((left + 4, top + TILE + 2),
                      f"true {y[j]}   c = {c[j]:.2f}   {rows[j].get('lighting', '')}",
                      fill=colour, font=small)
    # Colour scale for the overlays.
    bar = cv2.applyColorMap(np.tile(np.linspace(0, 255, 300).astype(np.uint8), (12, 1)), cv2.COLORMAP_INFERNO)
    bottom = len(ROWS) * (TILE + CAPTION) + 12
    sheet.paste(Image.fromarray(cv2.cvtColor(bar, cv2.COLOR_BGR2RGB)), (LABEL, bottom))
    draw.text((LABEL + 310, bottom - 3),
              f"density per cell, 0 to {vmax:.2f} shells (one cell = {block} x {block} px of the "
              f"{x.shape[1]} crop); c = sum of the map", fill="black", font=small)
    sheet.save(path)


def main(args):
    import keras

    import train_checker_v9  # noqa: F401 (registers the density head for loading)

    model = keras.models.load_model(args.model, compile=False)
    rows, x, y = load(args.prepared, {args.split})[args.split]
    maps = density_with_tta(model, x)
    c = maps.sum(axis=(1, 2))
    # The class scores are -s (c - k)^2, so the predicted count is the nearest of 6, 7 and 8.
    predicted = np.array(COUNTS)[np.abs(c[:, None] - np.array(COUNTS)).argmin(axis=1)]
    sharpness = float(np.exp(model.get_layer("count_scores").get_weights()[0]))

    print(f"Model {args.model}, {args.split} split, {len(y)} pits; learned sharpness s = {sharpness:.2f}")
    print(f"Per-pit accuracy (nearest count to the TTA sum): {(predicted == y).sum()}/{len(y)}")
    print("Count c by true count:   mean   sd     5%    50%    95%   within 0.5 of true")
    for count in COUNTS:
        v = c[y == count]
        q = np.percentile(v, [5, 50, 95])
        print(f"  true {count} ({len(v):>4} pits):  {v.mean():.2f}  {v.std():.2f}  "
              + "  ".join(f"{t:.2f}" for t in q) + f"   {np.mean(np.abs(v - count) < 0.5):.3f}")

    output = args.prepared / f"counts-{args.split}-{args.model.stem}.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "board", "pit", "count", "lighting", "overlap", "c", "predicted"])
        for row, t, value, p in zip(rows, y, c, predicted):
            writer.writerow([row["image"], row["board"], row["pit"], t, row.get("lighting", ""),
                             row.get("overlap", ""), f"{value:.3f}", p])
    print(f"Wrote per-pit counts to {output}")
    figure(rows, x, y, predicted, c, maps, args.per_row, args.seed, args.figure)
    print(f"Wrote the figure to {args.figure}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prepared", type=Path, help="prepared dataset containing pits.csv")
    parser.add_argument("--model", type=Path, help="run N checkpoint (default: full-n.keras in the dataset)")
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--figure", type=Path, default=Path("docs/progress-report/run-n-density-maps.png"))
    parser.add_argument("--per-row", type=int, default=4, help="example pits per row of the figure")
    parser.add_argument("--seed", type=int, default=0, help="seed for picking the example pits")
    args = parser.parse_args()
    args.model = args.model or args.prepared / "full-n.keras"
    main(args)

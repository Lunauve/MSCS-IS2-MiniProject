"""Prepare hand-labeled sungka board photos. See docs/proposal/02-initial-dataset-source-and-acquisition-plan.md.

The photos are hand-held, so the board sits in a slightly different place in each one. Each photo
is first aligned to the reference photo in calibration.json (SIFT features on the board and a
RANSAC homography), then the 14 pit boxes marked on the reference are cropped from it.

Each row of the manifest is one planned board, for example board/s01-01.jpg. Its photos are
found in the --photos folders by name: s01-01.jpg, or s01-01-1.jpg, s01-01-2.jpg, ... when the
same board was photographed several times. Rows without photos are skipped.

Photos that cannot be aligned reliably are skipped and listed in rejected.csv. Check the aligned
boards and boxes in check/*.jpg before training.

Each pit box (about 370-400 pixels square) is scaled and padded to --size pixels (default 128,
the size used up to run f; 256 from run g).
"""

import argparse
import csv
import hashlib
import json
import re
import shutil
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image, ImageOps


PITS = [f"{row}{i}" for row in ("T", "B") for i in range(1, 8)]
CONDITIONS = ("lighting", "overlap", "position")
EXTENSIONS = {".jpg", ".jpeg", ".png"}
FEATURE_WIDTH = 1600  # photos are matched at this width, then the homography is scaled up
MIN_INLIERS = 20
CHECK_COLUMNS, CHECK_PER_SHEET = 4, 40


def load_photo(path):
    with Image.open(path) as source:
        return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(source).convert("RGB")),
                            cv2.COLOR_RGB2BGR)


class Aligner:
    """Maps any photo of the board onto the reference photo."""

    def __init__(self, reference, boxes):
        self.size = reference.shape[1], reference.shape[0]
        self.sift = cv2.SIFT_create(6000)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        # Only use features on the board; the cloth underneath may shift between photos.
        corners = np.array(list(boxes.values()))
        pit = np.median(corners[:, 2] - corners[:, 0])
        left, top = corners[:, :2].min(axis=0) - (2 * pit, 0.6 * pit)
        right, bottom = corners[:, 2:].max(axis=0) + (2 * pit, 0.6 * pit)
        self.board = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
        scale, gray = self._gray(reference)
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, np.int32(self.board * scale), 255)
        self.ref_scale = scale
        self.ref_points, self.ref_features = self._features(gray, mask)
        self.matcher = cv2.BFMatcher()

    def _gray(self, photo):
        scale = min(1.0, FEATURE_WIDTH / photo.shape[1])
        small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return scale, self.clahe.apply(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

    def _features(self, gray, mask=None):
        points, features = self.sift.detectAndCompute(gray, mask)
        return np.float32([p.pt for p in points]), features

    def align(self, photo):
        """Return (aligned photo, inliers), or (None, reason) when the alignment is unreliable."""
        scale, gray = self._gray(photo)
        points, features = self._features(gray)
        if features is None or len(points) < MIN_INLIERS:
            return None, "too few features"
        good = [m for m, n in self.matcher.knnMatch(features, self.ref_features, k=2)
                if m.distance < 0.75 * n.distance]
        if len(good) < MIN_INLIERS:
            return None, f"only {len(good)} matches"
        source = points[[m.queryIdx for m in good]]
        target = self.ref_points[[m.trainIdx for m in good]]
        homography, inliers = cv2.findHomography(source, target, cv2.RANSAC, 4.0)
        inliers = int(inliers.sum()) if homography is not None else 0
        if inliers < MIN_INLIERS:
            return None, f"only {inliers} inliers"
        # Scale the homography from the small images up to the full-size photos.
        homography = (np.diag([1 / self.ref_scale, 1 / self.ref_scale, 1]) @ homography
                      @ np.diag([scale, scale, 1]))
        # The reference board, mapped back into the photo, must be a plausible board.
        board = cv2.perspectiveTransform(self.board[None], np.linalg.inv(homography))[0]
        area = cv2.contourArea(board) / cv2.contourArea(self.board)
        if not cv2.isContourConvex(np.int32(board)) or not 0.4 < area < 2.5:
            return None, f"implausible board shape ({inliers} inliers)"
        return cv2.warpPerspective(photo, homography, self.size, flags=cv2.INTER_LINEAR), inliers


def find_photos(rows, folders):
    """Map each manifest row id (s01-01) to its photos (s01-01.jpg or s01-01-<n>.jpg)."""
    photos, seen = {}, {}
    for folder in folders:
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            if path.name in seen:
                raise ValueError(f"{path.name} is in both {seen[path.name]} and {folder}")
            seen[path.name] = folder
            match = re.fullmatch(r"(.+?)(?:-(\d+))?", path.stem)
            row_id = match[1] if match[1] in rows else path.stem
            photos.setdefault(row_id, []).append(path)
    unplanned = sorted(p.name for row_id, paths in photos.items() if row_id not in rows for p in paths)
    if unplanned:
        print(f"Warning: {len(unplanned)} photos match no manifest row and are ignored: "
              + ", ".join(unplanned[:10]) + (" ..." if len(unplanned) > 10 else ""))
    for paths in photos.values():
        paths.sort(key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.stem)])
    return photos


def draw_check(aligned, boxes, label):
    corners = np.array(list(boxes.values()))
    pit = np.median(corners[:, 2] - corners[:, 0])
    left, top = (corners[:, :2].min(axis=0) - pit).clip(0).astype(int)
    right, bottom = (corners[:, 2:].max(axis=0) + pit).astype(int)
    tile = aligned[top:bottom, left:right].copy()
    for pit_name, (l, t, r, b) in boxes.items():
        cv2.rectangle(tile, (l - left, t - top), (r - left, b - top), (0, 255, 0), 5)
    tile = cv2.resize(tile, (900, round(900 * tile.shape[0] / tile.shape[1])), interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (len(label) * 15 + 10, 34), (0, 0, 0), -1)
    cv2.putText(tile, label, (5, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return tile


def save_check_sheets(tiles, folder):
    folder.mkdir()
    for start in range(0, len(tiles), CHECK_PER_SHEET):
        chunk = tiles[start:start + CHECK_PER_SHEET]
        height = max(t.shape[0] for t in chunk)
        rows = []
        for i in range(0, len(chunk), CHECK_COLUMNS):
            row = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
                   for t in chunk[i:i + CHECK_COLUMNS]]
            row += [np.zeros_like(row[0])] * (CHECK_COLUMNS - len(row))
            rows.append(np.hstack(row))
        cv2.imwrite(str(folder / f"sheet-{start // CHECK_PER_SHEET + 1:02d}.jpg"), np.vstack(rows),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])


def prepare(manifest, calibration, output, folders, only_stage=None, size=128):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    config = json.loads(calibration.read_text(encoding="utf-8-sig"))
    if "reference" not in config:
        raise ValueError(f"{calibration} has no reference photo. Run calibrate.py on one first.")
    boxes = {pit: config[pit] for pit in PITS}
    reference = load_photo(calibration.parent / config["reference"])
    if [reference.shape[1], reference.shape[0]] != config["size"]:
        raise ValueError("The reference photo's dimensions differ from calibration.json")
    for pit, (left, top, right, bottom) in boxes.items():
        if not (0 <= left < right <= reference.shape[1] and 0 <= top < bottom <= reference.shape[0]):
            raise ValueError(f"Invalid reference box for {pit}")
    aligner = Aligner(reference, boxes)

    with manifest.open(encoding="utf-8-sig", newline="") as src:
        reader = csv.DictReader(src)
        required = {"image", "session", "split", *PITS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Missing required manifest columns")
        conditions = [c for c in CONDITIONS if c in reader.fieldnames]
        rows = {Path(row["image"]).stem: row for row in reader
                if not only_stage or row.get("stage") == only_stage}
    photos = find_photos(rows, folders)

    splits, seen, tiles, rejected = {}, set(), [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f".prepared-{uuid4().hex}"
    (stage / "pits").mkdir(parents=True)
    try:
        with (stage / "pits.csv").open("w", encoding="utf-8", newline="") as dst:
            pits = csv.writer(dst)
            pits.writerow(["image", "photo", "set", "session", "board", "split", "pit", "count",
                           *conditions, "inliers"])
            for row_id, row in rows.items():
                if row_id not in photos:
                    continue
                session = row["session"]
                split = row["split"]
                if not session or split not in {"train", "validation", "test"}:
                    raise ValueError(f"{row_id}: invalid session or split")
                splits.setdefault(session, set()).add(split)
                if not row_id.startswith(session):
                    raise ValueError(f"{row_id}: the name does not start with its session {session}")
                counts = [int(row[pit]) for pit in PITS]
                # s05 rows are uniform all-6 / all-8 boards, so only mixed boards must total 98
                if not set(counts) <= {6, 7, 8} or (sum(counts) != 98 and len(set(counts)) != 1):
                    raise ValueError(f"{row_id}: recheck the recorded counts")
                for path in photos[row_id]:
                    photo = load_photo(path)
                    digest = hashlib.sha256(photo.tobytes()).digest()
                    if digest in seen:
                        raise ValueError(f"{path.name}: duplicate photo")
                    seen.add(digest)
                    aligned, inliers = aligner.align(photo)
                    if aligned is None:
                        rejected.append((path.name, inliers))
                        print(f"Skipped {path.name}: {inliers}")
                        continue
                    tiles.append(draw_check(aligned, boxes, f"{path.stem}  {inliers} inliers"))
                    rgb = Image.fromarray(cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
                    for pit, count in zip(PITS, counts):
                        tile = ImageOps.pad(rgb.crop(boxes[pit]), (size, size),
                                            method=Image.Resampling.LANCZOS)
                        filename = f"pits/{path.stem}_{pit}.png"
                        tile.save(stage / filename)
                        pits.writerow([filename, path.name, row_id, session, path.stem, split, pit,
                                       count, *(row[c] for c in conditions), inliers])
        if not tiles:
            raise ValueError("No photos were prepared. Check the --photos folders and the manifest.")
        save_check_sheets(tiles, stage / "check")
        with (stage / "rejected.csv").open("w", encoding="utf-8", newline="") as file:
            csv.writer(file).writerows([("photo", "reason"), *rejected])
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    missing = [row_id for row_id in rows if row_id not in photos]
    print(f"Prepared {len(tiles)} photos and {14 * len(tiles)} labeled pit crops in {output}.")
    print(f"Skipped {len(rejected)} photos that could not be aligned (see rejected.csv).")
    print(f"{len(missing)} manifest rows have no photos yet.")
    for session, used in sorted(splits.items()):
        if len(used) > 1:
            # Allowed on purpose: whole rows of one session can be held out (e.g. s02 dim rows)
            print(f"Note: session {session} spans splits {', '.join(sorted(used))} (split is set per row).")
    print(f"Check the aligned boards and boxes in {output / 'check'}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    for argument in ("manifest", "calibration", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--photos", type=Path, nargs="+", required=True,
                        help="folders with the named board photos, for example dataset/IS2-Dataset-S01")
    parser.add_argument("--stage", choices=("1", "2"), help="prepare only the rows of this stage")
    parser.add_argument("--size", type=int, default=128, help="side of the square pit crops in pixels")
    args = parser.parse_args()
    prepare(args.manifest, args.calibration, args.output, args.photos, args.stage, args.size)

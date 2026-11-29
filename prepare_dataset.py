"""Prepare hand-labeled sungka board photos. See 02-initial-dataset-source-and-acquisition-plan.md."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps


PITS = [f"{row}{i}" for row in ("T", "B") for i in range(1, 8)]
CONDITIONS = ("lighting", "overlap", "position")


def prepare(manifest, calibration, output, only_stage=None):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    sessions = json.loads(calibration.read_text(encoding="utf-8-sig"))
    splits = {}
    seen = set()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / f".prepared-{uuid4().hex}"
    stage.mkdir()
    try:
        with manifest.open(encoding="utf-8-sig", newline="") as src, (
            stage / "pits.csv"
        ).open("w", encoding="utf-8", newline="") as dst:
            boards = csv.DictReader(src)
            required = {"image", "session", "split", *PITS}
            if not required.issubset(boards.fieldnames or []):
                raise ValueError("Missing required manifest columns")
            pits = csv.writer(dst)
            conditions = [c for c in CONDITIONS if c in boards.fieldnames]
            pits.writerow(["image", "session", "board", "split", "pit", "count", *conditions])
            board = 0
            for row in boards:
                if only_stage and row.get("stage") != only_stage:
                    continue
                board += 1
                session = row["session"]
                split = row["split"]
                if not session or split not in {"train", "validation", "test"}:
                    raise ValueError(f"Board {board}: invalid session or split")
                if splits.setdefault(session, split) != split:
                    raise ValueError(f"Session {session} spans multiple splits")
                counts = [int(row[pit]) for pit in PITS]
                if not set(counts) <= {6, 7, 8} or sum(counts) != 98:
                    raise ValueError(f"Board {board}: recheck the recorded counts")
                config = sessions[session]
                with Image.open(manifest.parent / row["image"]) as source:
                    photo = ImageOps.exif_transpose(source).convert("RGB")
                if list(photo.size) != config["size"]:
                    raise ValueError(f"Board {board}: photo dimensions differ from calibration")
                digest = (photo.size, hashlib.sha256(photo.tobytes()).digest())
                if digest in seen:
                    raise ValueError(f"Board {board}: duplicate photo")
                seen.add(digest)
                for pit, count in zip(PITS, counts):
                    left, top, right, bottom = config[pit]
                    if not (0 <= left < right <= photo.width and 0 <= top < bottom <= photo.height):
                        raise ValueError(f"Board {board}: invalid crop for {pit}")
                    crop = photo.crop((left, top, right, bottom))
                    tile = ImageOps.pad(crop, (128, 128), method=Image.Resampling.LANCZOS)
                    tile.info.clear()
                    filename = f"{board:05d}_{pit}.png"
                    tile.save(stage / filename)
                    pits.writerow([filename, session, board, split, pit, count,
                                   *(row[c] for c in conditions)])
        if not seen:
            raise ValueError("The manifest contains no photos")
        stage.rename(output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"Prepared {len(seen)} boards and {14 * len(seen)} labeled pit crops.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("manifest", "calibration", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--stage", choices=("1", "2"), help="prepare only the rows of this stage")
    args = parser.parse_args()
    prepare(args.manifest, args.calibration, args.output, args.stage)

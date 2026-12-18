"""Copy one session's phone photos to the file names planned in labels.csv.

Take the photos in the order of the plan and delete any retakes on the phone, so that
the number of photos matches the plan. Photos are matched to rows in file-name order.
"""

import argparse
import csv
import shutil
from pathlib import Path


EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic"}


def name_photos(manifest, session, stage, folder):
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file)
                if row["session"] == session and row["stage"] == stage]
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)
    if len(photos) != len(rows):
        raise SystemExit(f"Found {len(photos)} photos in {folder} but the plan has {len(rows)} "
                         f"for session {session}, stage {stage}. Remove retakes or missing shots first.")
    targets = [manifest.parent / row["image"] for row in rows]
    if any(target.exists() for target in targets):
        raise SystemExit("Some planned photos already exist. Nothing was copied.")
    for photo, target, row in zip(photos, targets, rows):
        if photo.suffix.lower() != target.suffix.lower():
            raise SystemExit(f"{photo.name}: expected a {target.suffix} photo. Nothing was copied.")
    for photo, target, row in zip(photos, targets, rows):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(photo, target)
        print(f"{photo.name} -> {row['image']}   ({row['note']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, help="folder with this session's photos from the phone")
    parser.add_argument("session", help="session name, for example s01")
    parser.add_argument("--stage", choices=("1", "2"), required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/labels.csv"))
    args = parser.parse_args()
    name_photos(args.manifest, args.session, args.stage, args.folder)

"""Mark the 14 small pits on one board photo of a session. See 02-initial-dataset-source-and-acquisition-plan.md.

A window opens for each pit in the order T1..T7 (top row, left to right), then B1..B7.
Drag a box around the pit and press Enter. Press c to redo the current box.
The boxes are saved to calibration.json under the session name, with a preview image.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


PITS = [f"{row}{i}" for row in ("T", "B") for i in range(1, 8)]


def calibrate(photo_path, session, calibration):
    with Image.open(photo_path) as source:
        photo = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(source).convert("RGB")),
                             cv2.COLOR_RGB2BGR)
    height, width = photo.shape[:2]
    scale = min(1.0, 1500 / width, 850 / height)
    shown = cv2.resize(photo, (round(width * scale), round(height * scale)))
    boxes = {}
    for pit in PITS:
        title = f"Box {pit} ({'top' if pit[0] == 'T' else 'bottom'} row, pit {pit[1]} from left), then Enter"
        while True:
            x, y, w, h = cv2.selectROI(title, shown, showCrosshair=False)
            if w and h:
                break
        cv2.destroyWindow(title)
        boxes[pit] = [round(x / scale), round(y / scale), round((x + w) / scale), round((y + h) / scale)]
        cv2.rectangle(shown, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(shown, pit, (x + 4, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    sessions = json.loads(calibration.read_text(encoding="utf-8")) if calibration.exists() else {}
    sessions[session] = {"size": [width, height], **boxes}
    calibration.write_text(json.dumps(sessions, indent=1), encoding="utf-8")
    preview = calibration.with_name(f"calibration-{session}.jpg")
    cv2.imwrite(str(preview), shown)
    print(f"Saved {session} to {calibration}. Check the boxes in {preview}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("photo", type=Path, help="any board photo from the session")
    parser.add_argument("session", help="session name, for example s01")
    parser.add_argument("--calibration", type=Path, default=Path("calibration.json"))
    args = parser.parse_args()
    calibrate(args.photo, args.session, args.calibration)

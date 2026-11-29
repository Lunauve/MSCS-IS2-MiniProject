# Data Collection Steps

Step-by-step guide for photographing the sungka dataset. The reasoning behind it is in [Section 02](02-initial-dataset-source-and-acquisition-plan.md).

## The key idea

- Every photo shows the **whole board**. Do not photograph single pits. The scripts cut out the 14 small pits, so the training images look exactly like what the app will see.
- `labels.csv` is the **shot list**. Each row is one photo and already says how many shells go in each pit, plus the lighting and arrangement. Follow it row by row.
- Every board uses all 98 shells, and every pit holds 6, 7 or 8.

| Stage | What | Photos |
|---|---|---|
| 1 | Mixed-count boards (feasibility test): 5 pits of 6, 4 of 7, 5 of 8 | 4 sessions × 10 = **40** (560 pit examples) |
| 2 | All-7 boards + boards with one shell moved | 4 sessions × 15 = **60** |

| Session | Split |
|---|---|
| s01, s02 | train |
| s03 | validation |
| s04 | test (do not look at results on it while tuning) |

## Setup (once)

1. **Phone camera:** set it to JPG. On an iPhone: Settings → Camera → Formats → *Most Compatible*. No zoom, flash off.
2. **Overhead mount:** place the phone **directly above** the board, for example on two stacks of books with a ruler across them, or a phone tripod. The whole board must be in frame.
3. **Orientation:** keep the board horizontal in the photo.
   - **Top row** = the row at the top of the photo, pits **T1–T7 from left to right**.
   - **Bottom row** = **B1–B7 from left to right**.
   - The two big end stores are ignored.
4. **Marking:** tape the board corners and the phone/stand position.
5. Open `labels.csv` in Excel so you can read the rows.
6. Install the requirements once: `python -m pip install -r requirements.txt`

## Stage 1: Feasibility test (40 photos)

Repeat for each session: **s01, s02, s03, s04**.

1. Set up the board and phone. For each new session, take the phone off the stand, move the board, and set them up again.
2. Take **10 photos**, following rows `sXX-01` → `sXX-10` of the shot list:
   - [ ] Put the exact count in each pit from columns T1…B7. **Recount each pit.**
   - [ ] Arrange the shells as the `overlap` column says:
     - For repeated touching shots under the same light, use the pit counts on each shot's own row.
     - *touching*: let the shells settle together naturally in each curved pit
     - *stacked*: shells piled so some are partly hidden
   - [ ] Set the light as the `lighting` column says:
     - *daylight*: window light, lamp off
     - *lamp*: lamp on
     - *dim*: curtains closed, lights low
   - [ ] For row 10 (*off-center*), shift or tilt the phone slightly.
   - [ ] Take **one** photo. If it's blurry, **delete it on the phone** and retake it, so the photo order matches the list.
3. Copy the session's 10 photos into a folder, e.g. `phone/s01/`, then run:
   ```
   python name_photos.py phone/s01 s01 --stage 1
   python calibrate.py board/s01-01.jpg s01
   ```
   `calibrate.py` opens the photo. Drag a box around each pit when asked (T1…T7, then B1…B7) and press **Enter** after each one. Press **c** to redo a box. Check the preview image `calibration-s01.jpg` afterward.

**Tips**
- Daylight shots need daylight, so do the daylight rows while it's light out.
- To change a board to the next pattern, adjust only the pits whose count changes. Each session takes about 30–45 minutes.

When all four sessions are done, run:
```
python prepare_dataset.py labels.csv calibration.json prepared-stage1 --stage 1
python train_checker.py prepared-stage1
```
Screenshot the **confusion matrix** and the **By lighting / overlap / position** results. This is the feasibility evidence for the professor.

**Decision:** if 6, 7 and 8 are mostly correct on s04, continue to Stage 2. If one condition fails badly (for example *dim* or *stacked*), report it and fix the setup for Stage 2, for example by always using the lamp.

## Stage 2: Setup boards (60 photos)

For shots marked `natural`, place the listed count in each pit and leave the shells as they settle. Touching or partial overlap is fine.

For each session, follow rows `sXX-11` → `sXX-25`. Doing this right after Stage 1 in the same setup lets you reuse the calibration. Otherwise, set the session up again and re-run `calibrate.py`.

1. Start from **7 shells in every pit** and take that photo.
2. For each "Start from all 7, move 1 shell from X to Y" row:
   - [ ] Move one shell from pit X to pit Y.
   - [ ] Photograph.
   - [ ] **Move it back.**
3. Before each photo, lift and drop the shells in every pit, keeping each pit's count, so the arrangement changes.
4. The lighting changes every 5 photos (daylight → lamp → dim).

Then copy the photos and run:
```
python name_photos.py phone/s01-stage2 s01 --stage 2
python prepare_dataset.py labels.csv calibration.json prepared-all
python train_checker.py prepared-all
```
This trains on both stages. It reports per-pit accuracy plus the **successful correction rate**, **false-alarm rate** and **unsupported-pattern rate**.

## Rules that matter most

- **Recount before every photo.** If what's on the board differs from the row, fix the row in `labels.csv` before moving on.
- **Keep photo order = shot list order.** Delete retakes on the phone.
- **Never mix sessions.** Each session is its own camera setup and its own calibration.
- **Don't tune on s04.** It is the test set.

## Progress checklist

| Session | Stage 1 photos | Calibrated | Stage 2 photos |
|---|---|---|---|
| s01 | [ ] | [ ] | [ ] |
| s02 | [ ] | [ ] | [ ] |
| s03 | [ ] | [ ] | [ ] |
| s04 | [ ] | [ ] | [ ] |

- [ ] Stage 1 trained, confusion matrix screenshotted
- [ ] Stage 2 trained, board-level rates recorded

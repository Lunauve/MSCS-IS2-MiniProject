# Data Collection Steps

Step-by-step guide for photographing the sungka dataset. The reasoning behind it is in [Section 02](02-initial-dataset-source-and-acquisition-plan.md).

## The key idea

- Every photo shows the **whole board**. Do not photograph single pits. The scripts cut out the 14 small pits, so the training images look exactly like what the app will see.
- **No tripod needed.** Photos are taken by hand. `prepare_dataset.py` aligns every photo to one reference photo before cutting out the pits, so the board may sit in a slightly different place in each shot.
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
2. **Hold the phone roughly overhead:** the whole board, including both end stores, must be in frame. Small shifts, zoom changes and tilt are fine.
3. **Orientation:** keep the board horizontal in the photo.
   - **Top row** = the row at the top of the photo, pits **T1–T7 from left to right**.
   - **Bottom row** = **B1–B7 from left to right**.
   - The two big end stores are ignored.
4. Open `labels.csv` in Excel so you can read the rows.
5. Install the requirements once: `python -m pip install -r requirements.txt`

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
   - [ ] For row 10 (*off-center*), shift or tilt the phone noticeably.
   - [ ] Take the photos for the row (s01 used **5 shots per row**). If one is blurry, **delete it on the phone** and retake it.
3. Copy the session's photos into its own folder, e.g. `dataset/IS2-Dataset-S02/`, and name them after their row: `s02-01-1.jpg` … `s02-01-5.jpg` (or `s02-01.jpg` for a single shot).

**Reference calibration (already done).** The 14 pit boxes are marked once, on the reference photo `dataset/IS2-Dataset-S01/s01-01-1.jpg`, and saved in `calibration.json`. You do not need to calibrate each session. To redo it, run `python calibrate.py dataset/IS2-Dataset-S01/s01-01-1.jpg`, drag a box around each pit when asked (T1…T7, then B1…B7), press **Enter** after each one (**c** redoes a box), and check `calibration-reference.jpg`.

**Tips**
- Daylight shots need daylight, so do the daylight rows while it's light out.
- To change a board to the next pattern, adjust only the pits whose count changes. Each session takes about 30–45 minutes.

When all four sessions are done, run (list every session folder after `--photos`):
```
python prepare_dataset.py labels.csv calibration.json dataset/prepared-stage1 --stage 1 --photos dataset/IS2-Dataset-S01 dataset/IS2-Dataset-S02 dataset/IS2-Dataset-S03 dataset/IS2-Dataset-S04
python train_checker.py dataset/prepared-stage1
```
**Before training, open `check/sheet-*.jpg` in the output folder.** It shows every aligned board with the 14 boxes. Every box must sit on its pit. Photos that could not be aligned are skipped and listed in `rejected.csv`; retake them if there are many.
Screenshot the **confusion matrix** and the **By lighting / overlap / position** results. This is the feasibility evidence for the professor.

**Decision:** if 6, 7 and 8 are mostly correct on s04, continue to Stage 2. If one condition fails badly (for example *dim* or *stacked*), report it and fix the setup for Stage 2, for example by always using the lamp.

## Stage 2: Setup boards (60 photos)

For shots marked `natural`, place the listed count in each pit and leave the shells as they settle. Touching or partial overlap is fine.

For each session, follow rows `sXX-11` → `sXX-25`, in the same sitting as Stage 1. The reference calibration applies to every session.

1. Start from **7 shells in every pit** and take that photo.
2. For each "Start from all 7, move 1 shell from X to Y" row:
   - [ ] Move one shell from pit X to pit Y.
   - [ ] Photograph.
   - [ ] **Move it back.**
3. Before each photo, lift and drop the shells in every pit, keeping each pit's count, so the arrangement changes.
4. The lighting changes every 5 photos (daylight → lamp → dim).

Then copy and name the photos as in Stage 1 and run:
```
python prepare_dataset.py labels.csv calibration.json dataset/prepared-all --photos dataset/IS2-Dataset-S01 dataset/IS2-Dataset-S02 dataset/IS2-Dataset-S03 dataset/IS2-Dataset-S04
python train_checker.py dataset/prepared-all
```
This trains on both stages. It reports per-pit accuracy plus the **successful correction rate**, **false-alarm rate** and **unsupported-pattern rate**.

## Rules that matter most

- **Recount before every photo.** If what's on the board differs from the row, fix the row in `labels.csv` before moving on.
- **Name every photo after its row** (`s01-01-1.jpg`). Delete retakes on the phone.
- **Never mix sessions.** Each session is its own folder and its own split.
- **Whole board in frame**, board horizontal, T1 at the top left.
- **Don't tune on s04.** It is the test set.

## Progress checklist

| Session | Stage 1 photos | Stage 2 photos | Aligned and checked |
|---|---|---|---|
| s01 | [x] (9 of 10 rows, no s01-10) | [x] | [x] |
| s02 | [ ] | [ ] | [ ] |
| s03 | [ ] | [ ] | [ ] |
| s04 | [ ] | [ ] | [ ] |

- [ ] Stage 1 trained, confusion matrix screenshotted
- [ ] Stage 2 trained, board-level rates recorded

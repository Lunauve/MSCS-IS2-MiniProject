# Sungka Setup Checker

Detects sungka setup errors from one overhead photo: a CNN trained from scratch counts the shells in each of the 14 small pits (6, 7 or 8) and flags the pits that are one short or one extra.

![Sungka board, daylight](docs/readme/board-daylight.jpg)

A correct board has 7 shells in each small pit, 98 in all. If one shell lands in the wrong pit, the total is still 98, but one pit has 6 and another has 8. Only a per-pit count catches it.

## Dataset

All photos are original overhead phone shots of one board, taken over five sessions (s01 to s05). Every pit was counted by hand before each photo.

- 92 board setups x 5 shots = 460 photos, cropped into 6,440 pits
- Daylight, lamp and dim light; shells spread out, touching or stacked
- s05 has all-6 and all-8 boards, so 6s and 8s are less rare
- Split by setup (train 3,570 / validation 1,400 / test 1,470 pits), so no setup appears in two splits

| Daylight | Lamp | Dim |
| --- | --- | --- |
| ![](docs/readme/board-daylight.jpg) | ![](docs/readme/board-lamp.jpg) | ![](docs/readme/board-dim.jpg) |

Each photo is aligned to a reference board (SIFT + RANSAC homography), and the 14 small pits are cropped to 128 x 128. Some crops:

![Pit crops with 6, 7 and 8 shells in each lighting](docs/readme/pit-crops.png)

## Model

The final model, run n (`src/train_checker_v9.py`), is a small CNN of about 0.3 M parameters. It sums a density map to get a shell count `c` for each pit, then picks 6, 7 or 8 from that count.

![Run n CNN architecture](docs/readme/architecture.png)

At test time each pit is scored in 8 rotations and flips, and the probabilities are averaged.

## Results

| | Test macro-F1 (per pit) |
| --- | --- |
| OpenCV baseline (threshold + connected regions) | 0.154 |
| Run n + test-time augmentation (mean of 3 seeds) | **0.849** (0.837 to 0.858) |

Whole boards are not reliable yet: the model averages about 2 wrong pits per photo, so only 15 to 18 of the 105 test photos have every pit right. See `dataset/full-s01-s04/RUN-NOTES.md` for every run.

## App

Upload a board photo. If every pit has 7 shells, the app says the setup looks correct. Otherwise it lists each pit that is off, for example "has 6 shells, add 1 shell" or "has 8 shells, remove 1 shell".

## Layout

```
app.py              Streamlit app (upload a board photo, see which pits are wrong)
requirements.txt
src/                Pipeline scripts, run from the project root
  calibrate.py        mark the 14 pit boxes on the reference photo -> data/calibration.json
  name_photos.py      copy a session's phone photos to the names planned in data/labels.csv
  prepare_dataset.py  align each photo to the reference and crop the pits
  train_checker_v5.py ... v9.py  training (v9 = run n, the final density count head)
  train_checker_v8.py score saved checkpoints with test-time augmentation
  density_maps.py     figure of run n's density maps
  legacy/             train_checker v1-v4 (runs a-h)
data/               labels.csv (shot list and counts), calibration.json (pit boxes)
dataset/            raw photos (IS2-Dataset-S0X), prepared crops, splits, checkpoints, logs
  full-s01-s04/RUN-NOTES.md   log of every run (c-o) and its results
docs/
  proposal/         sections 01-04, project specs, SUNGKA.md
  paper/            the paper (.tex / .pdf)
  progress-report/  progress report and its figures
  presentation/     slides
  readme/           images used in this README
tools/              tectonic.exe (LaTeX compiler, not tracked)
```

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

The app uses run n's checkpoint, `dataset/full-s01-s05-resplit/full-n.keras`.

Example pipeline commands (from the project root):

```
python src/prepare_dataset.py data/labels.csv data/calibration.json dataset/prepared-s05 --photos dataset/IS2-Dataset-S05
python src/train_checker_v9.py dataset/full-s01-s05-resplit
python src/train_checker_v8.py dataset/full-s01-s05-resplit --model dataset/full-s01-s05-resplit/full-n.keras --tta
```

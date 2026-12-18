# Sungka Setup Checker

Detects sungka setup errors from one overhead photo: a CNN trained from scratch counts the shells in each of the 14 small pits (6, 7 or 8) and flags the pits that are one short or one extra.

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

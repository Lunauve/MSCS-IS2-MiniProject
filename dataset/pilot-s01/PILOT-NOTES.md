# s01 pilot (rehearsal): notes

**This is not the feasibility result.** The official feasibility test uses Stage 1 rows: train on s01 + s02, validate on s03, test on s04. This pilot uses s01 alone to catch problems with the photos, crops or model before s02–s04 are shot. Its scores will run high (one session, one board setup).

## Data
A copy of `dataset/prepared-s01` (pits/ + pits.csv) with the `split` column reassigned **by row**. All 5 shots of a row stay in the same split. The shells are re-dropped between shots, so each shot is a different arrangement. `prepared-s01` and the raw s01 folder are unchanged.

| Split | Rows | Pits | 6 / 7 / 8 |
|---|---|---|---|
| train | 01, 03, 04, 06, 07, 09, 11, 12, 13, 16, 17, 18, 21, 22, 23 | 1,050 | 180 / 690 / 180 |
| validation | 14, 19, 24 | 210 | 15 / 180 / 15 |
| test | 02, 05, 08, 15, 20, 25 | 420 | 90 / 240 / 90 |

For each lighting condition: train = touching A, stacked, all-7 and 2 one-shell-moved boards; validation = 1 one-shell-moved board; test = touching B and 1 one-shell-moved board. There is no stacked and no all-7 board in test, so this pilot gives no stacked accuracy and no false-alarm rate.

## Runs (2026-11-30, seed 0; 60 epochs unless the flags say otherwise)

| Run | Command flags | Log | Training loss (ep 1 → 60) | Test per-pit | Test macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|---|---|---|
| 1 | default (Section 03 CNN + augmentation) | `train-log.txt` | 1.10 → 1.09 (flat) | 197/420 | 0.374 | 38/90, 148/240, 11/90 |
| a | `--no-augment` | `train-log-noaug.txt` | 1.10 → 0.93 (slow) | 158/420 | 0.381 | 57/90, 58/240, 43/90 |
| b | `--no-augment --extra-block` | `train-log-b.txt` | 1.10 → 0.67 (faster, still falling) | 166/420 | 0.359 | 32/90, 107/240, 27/90 |
| b200 | `--no-augment --extra-block --epochs 200` | `train-log-b200.txt` | 1.10 → 0.07 at ep 180 (fits; unstable at ep 200: 0.48) | 219/420 | 0.445 | 35/90, 160/240, 24/90 |
| c | `--extra-block --epochs 200` (augmentation on) | `train-log-c.txt` | 1.10 → 0.84 (slow, still falling) | 229/420 | 0.506 | 30/90, 148/240, 51/90 |

The OpenCV baseline scored 37/420 (macro-F1 0.127; dim 0/140). Touching shells merge into one region, so most pits are counted as fewer than 6.

**Reading so far.** Run 1 never fit the training set (its loss stayed at ln 3, which is guessing), so its test score says nothing about feasibility. Run (a) shows the crops do carry a learnable signal, but the 3-layer network learns it very slowly. Each of its features sees a patch smaller than one shell. Run (b) adds a fourth block (pool + 128-filter conv) so each feature covers about one whole shell.

Run (b) learns about twice as fast as (a), but it still has not fit the training set after 60 epochs (loss 0.67). Validation macro-F1 peaked at 0.31 at epoch 24, so the saved "best" model is an early, half-trained one, and its test score (0.359) is still near chance. With only 15 sixes and 15 eights, validation is too small to pick an epoch reliably. Next: train longer so the model can actually fit the training set before judging the test score.

Run b200 fits the training set (loss 0.07 at epoch 180), but test stays low (macro-F1 0.445; best validation 0.47 at epoch 163). That is the "memorizes, doesn't generalize" outcome: 1,050 crops without augmentation are learned by heart. It almost never swaps 6 and 8 (6→8: 6 of 90; 8→6: 8 of 90). Most errors are 6 or 8 called 7, so it has a real but weak ordering signal. The fixes are augmentation (run c) and more data (s02). Not a capture problem.

Run (c) turns augmentation back on. Training is much slower (loss 0.84 at epoch 200, flat until about epoch 60), but test is the best so far: 229/420, macro-F1 0.506. 6 and 8 are almost never swapped (6→8: 0 of 90; 8→6: 2 of 90). Best validation was 0.39 at epoch 157; validation is too small to track test closely. Daylight 86/140, lamp 82/140, dim 61/140.

**Pilot conclusion (stop here).** The pipeline works end to end. The crops carry a real "fewer vs. more shells" signal: 6↔8 swaps are near zero and 6 and 8 mostly fail only toward 7. The Section 03 CNN is too small to use it (it needs `--extra-block`), and about 1,000 training crops from one session are not enough to generalize. More tuning on these 6 test rows would just fit this split. The next real step is more data (s02–s04), not more pilot runs. Nothing found requires changing how the photos are taken. Dim light is the weakest condition in every run, so watch it in the real test.

## Proposed pass marks (to fix before seeing s04)
- **Feasible:** each of 6, 7 and 8 at least 80% correct on test (macro-F1 ≥ 0.80), and clearly better than the OpenCV baseline.
- **Partly feasible:** passes in daylight and lamp light but fails in dim light or on stacked shells. Report it and fix the capture for Stage 2.
- **Not feasible:** a class stays near chance even when the model fits the training crops.
- The app needs a stricter bar: about 98% per-pit accuracy, so that roughly 75% of boards are fully correct (0.98¹⁴ ≈ 0.75).

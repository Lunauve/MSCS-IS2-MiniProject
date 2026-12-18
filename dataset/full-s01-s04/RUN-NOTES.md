# Full dataset (s01–s04): run notes

The first model runs on the real split. Each run changes one thing from the run before it, so the effect of each change can be read on its own.

Paths: the scripts named below now live in `src/` (v1–v4 in `src/legacy/`), and `labels.csv` and `calibration.json` in `data/`. Run commands from the project root, for example `python src/train_checker_v9.py dataset/full-s01-s05-resplit`.

## Data
`pits.csv` joins the `pits.csv` files of `prepared-s01` to `prepared-s04`. The image paths point back into those folders (`../prepared-s0X/pits/...`), so no crops are copied and the prepared folders are unchanged. The split comes from `labels.csv`, including the 16 pooled s01/s02 dim rows (see the dim workaround). Row 10 has no photos in any session.

| Split | Pits | 6 / 7 / 8 |
|---|---|---|
| train | 2,800 | 475 / 1,850 / 475 |
| validation | 1,400 | — |
| test | 1,400 | 245 / 910 / 245 |

**Dim caveat:** dim is tested on held-out *rows* of s01/s02, not on a held-out session, because the other photos from those sessions are in training.

## Scripts
| Script | Model | Used by |
|---|---|---|
| `train_checker.py` | Section 03 CNN; `--extra-block` adds a fourth block (128 filters). One conv per block, no batch norm. | runs 1, a, b, b200, c (pilot) and run c (here) |
| `train_checker_v2.py` | Copy of `train_checker.py`. Every block has **two** convs, each followed by **batch normalization** (conv → BN → ReLU). `--extra-block` gives 4 blocks (16, 32, 64, 128 filters). Everything else is the same. 295k parameters. | run d |
| `train_checker_v3.py` | Copy of `train_checker_v2.py` (same model). Adds a **cosine learning-rate schedule**: the rate starts at 0.001 (Adam default) and falls smoothly to 0.00001 at the last epoch (`CosineDecay`, alpha 0.01). The first version (commit `d5d1487`) used `ReduceLROnPlateau` on the training loss instead; see run e0. | e0 (first version), e |
| `train_checker_v4.py` | Copy of `train_checker_v3.py` (same schedule). Adds `--fifth-block`: five blocks (16, 32, 64, 128, 128 filters), with 2×2 max pooling between blocks. The receptive field grows from about 68 px to about 140 px. On 256 crops, the last block gives 16×16 maps before global average pooling. `--fifth-block` already includes the fourth block, so `--extra-block` is not needed. | h |
| `train_checker_v5.py` | Copy of `train_checker_v4.py` (same model and schedule). The frequency-balanced class weight for 8 is multiplied by `--eight-weight` (default 1.25; run j is 1.0). Reports two board rules: per-pit counts, and a probability comparison that ranks all-sevens against every 8-to-6 move by summed log probabilities (`--board-margin`, default ln 2). `--evaluate-model` scores a saved checkpoint on validation. | k |
| `train_checker_v6.py` | Uses the v5 model and weights, trained with its own loop. Adds an auxiliary **ranking loss** (`--rank-weight`, default 0.25): each step also feeds one moved training board (14 pits) and trains the model to pick out which of the 14 pits holds the 8 and which holds the 6 (a softmax over the pits of log p(8) − log p(7), and of log p(6) − log p(7)). The saved checkpoint is the epoch with the most validation moved photos whose top-ranked pair is the true move, with macro-F1 as the tie-break. A third board rule (accept / move / recount) uses thresholds fitted on the validation setups and frozen before test. The checkpoint has no optimizer state, so it is about a third the size of a v5 one. | l |
| `train_checker_v7.py` | Runs the v5 model and training with `quadrant_pooling=True` (4 blocks, 8-weight 1.25, cosine schedule, no baseline, no board metrics). **Quadrant pooling** replaces global average pooling with a 2×2 average over the 16×16 final maps, so the dense layer sees 4 × 128 features (one set per quarter of the pit) instead of 128. | m |
| `train_checker_v8.py` | No training. Scores saved checkpoints on validation (add `--test` only for a frozen setup). `--tta` averages the 8 rotations and flips of each crop; several `--model` paths are averaged; `--offsets` fits log-probability offsets for 6 and 8 on validation and freezes them. | v8 evaluations |
| `train_checker_v9.py` | Run M's backbone (same blocks; the same seed gives the same starting conv weights) with a **density counting head** instead of pooling and a dense layer: a 1×1 conv with softplus gives a 16×16 density map (≥ 0), its sum is the count c, and class k scores −s(c − k)² with s learned, then softmax. The density bias starts each pit at about 7. Training, class weights and checkpoint choice are v5's (`main(build=...)`). | n |

## Runs (2026-12-12, seed 0, CPU; run c about 10 s per epoch, run d about 50 s)

| Run | Script and flags | Model | Log | Training loss (ep 1 → 200) | Best val macro-F1 | Test per-pit | Test macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|---|---|---|---|---|
| c | `train_checker.py --extra-block --epochs 200` (augmentation on) | `full-c.keras` | `train-log-c.txt` | 1.10 → 0.80 (flat until ~ep 30) | 0.550 (ep 158) | 835/1400 | 0.549 | 142/245, 560/910, 133/245 |
| d | `train_checker_v2.py --extra-block --epochs 200` (augmentation on) | `full-d.keras` | `train-log-d.txt` | 1.12 → 0.30 (no flat start; still falling) | 0.691 (ep 148) | 1014/1400 | 0.666 | 152/245, 722/910, 140/245 |
| e0 | `train_checker_v3.py` first version (plateau schedule) `--extra-block --epochs 200` | `full-e-plateau-stopped.keras` (deleted) | `train-log-e-plateau-stopped.txt` (deleted) | stopped at ep 98: 1.12 → 0.49, same as d | 0.661 (ep 90), same as d | — | — | — |
| e | `train_checker_v3.py --extra-block --epochs 200` (cosine schedule, augmentation on) | `full-e.keras` | `train-log-e.txt` | stopped at ep 33 (2026-12-13) | — | — | — | — |
| f | same as e, on the GPU (WSL2), `--skip-baseline` | `full-f.keras` | `train-log-f.txt` | 1.12 → 0.31 (same as d) | 0.690 (ep 159) | 1028/1400 | 0.681 | 146/245, 717/910, 165/245 |
| g | same as f, on 256 crops (`dataset/prepared-all-256`) | `full-g.keras` (in `prepared-all-256`) | `train-log-g.txt` (in `prepared-all-256`) | 1.11 → 0.44 | 0.642 (ep 106) | 909/1400 | 0.609 | 147/245, 601/910, 161/245 |
| h | `train_checker_v4.py --fifth-block --epochs 200 --skip-baseline` on 256 crops (cosine schedule, augmentation on, GPU) | `full-h.keras` (in `prepared-all-256`) | `train-log-h.txt` (in `prepared-all-256`) | 1.11 → 0.31 (same as f) | 0.685 (ep 157) | 990/1400 | 0.660 | 183/245, 672/910, 135/245 |
| i | same as f, on `full-s01-s05` (adds s05: all-6 / all-8 boards, train only) | `full-i.keras` (in `full-s01-s05`) | `train-log-i.txt` (in `full-s01-s05`) | 1.11 → 0.26 | 0.669 (ep 129) | 887/1400 | 0.618 | 199/245, 507/910, 181/245 |

Test by lighting (accuracy / macro-F1):

| Run | Daylight | Lamp | Dim |
|---|---|---|---|
| c | 0.646 / 0.613 | 0.598 / 0.552 | 0.493 / 0.427 |
| d | 0.752 / 0.705 | 0.738 / 0.663 | 0.643 / 0.596 |
| f | 0.780 / 0.743 | 0.721 / 0.647 | 0.668 / 0.619 |
| g | 0.670 / 0.649 | 0.713 / 0.640 | 0.482 / 0.483 |
| h | 0.725 / 0.693 | 0.721 / 0.666 | 0.643 / 0.579 |
| i | 0.571 / 0.577 | 0.664 / 0.634 | 0.696 / 0.662 |

The OpenCV baseline scored 141/1400 (macro-F1 0.149; dim 0/280).

**Run c.** This is the best pilot setup, run on the full dataset. It beats the pilot (0.506 → 0.549), so the extra data helped. It still underfits: the loss is 0.80 at epoch 200, and every lighting condition is far below the 0.80 pass mark. At board level it is not usable yet: 0/45 one-shell-moved boards fixed and 15/15 false alarms. Dim is the weakest condition (8s only 27% correct). But daylight is only 0.61 too, so the model is the bottleneck, not the dim data. No s03/s04 dim reshoot for now.

**Run d.** Same as c, but with batch norm and two convs per block. The goal is to make training fit better (a lower loss, no long flat start). How to read it:
- loss well below 0.80 and test above 0.549: training was the bottleneck; tune the learning rate or epochs next.
- loss falls but test does not improve: it is memorizing; add stronger augmentation or dropout next.
- loss still stuck: try larger crops from the originals next.

Result: the first outcome. The loss fell from 1.12 to 0.30, with no flat start (0.84 by epoch 25, which run c only reached at epoch 150). Test went from 0.549 to 0.666, and every lighting condition improved: daylight 0.61 → 0.71, lamp 0.55 → 0.66, dim 0.43 → 0.60. 6 and 8 are almost never swapped (6→8: 0; 8→6: 1). Errors are still mostly 6 or 8 called 7, and 7 called 6 (134). Board level is still not usable: 2/45 one-shell-moved boards fixed and 15/15 false alarms, because one wrong pit out of 14 is enough to raise an alarm. Validation jumps a lot from epoch to epoch (0.1–0.69), and the loss was still falling at epoch 200. Each epoch takes about 50 s (run c: 10 s), so the full run takes about 2.8 h. Dim is still the weakest condition, but it is only about 0.07–0.11 behind lamp, and all three are below the 0.80 mark. Still no s03/s04 dim reshoot.

**Run e0 (stopped).** Same as d, plus `ReduceLROnPlateau` (halve the rate after 10 epochs without a new low in the *training* loss). It never cut the rate: the training loss kept setting a new low every few epochs. The jumping is in the *validation* score, which this schedule does not watch. Up to epoch 98 it matched run d exactly (same seed, same rate), so it would have been a 3-hour copy of d. Stopped at epoch 98 on 2026-12-12. Lesson: a plateau schedule on the training loss does nothing while the loss creeps down; use a fixed schedule.

**Run e.** Same as d, plus a cosine schedule: the learning rate falls smoothly from 0.001 to 0.00001 over the 200 epochs, whatever the loss does. In run d, validation macro-F1 jumped between 0.1 and 0.69, and the loss was still falling at epoch 200. Smaller steps in the late epochs should make them steadier and let the model settle. How to read it:
- validation steadier and test above 0.666: keep the schedule; next, try bigger crops (more detail per shell).
- validation steadier but test about the same: the schedule is not the limit; next, try larger crops or more data.
- test lower: the rate fell too fast for the model to finish learning; next, try more epochs with the same schedule.

The first attempt at run e stopped at epoch 39 on 2026-12-12, 22:59, without an error in the log (best val macro-F1 so far 0.572 at ep 37). Its log and checkpoint (`train-log-e-interrupted-ep39.txt`, `full-e-interrupted-ep39.keras`) were later deleted in the project cleanup. Run e was restarted from scratch on 2026-12-13 with the same command (the cosine schedule needs the full 200 epochs in one go).

The second attempt (2026-12-13, CPU) also stopped without an error, at epoch 33 (log ends at 19:14; best val so far 0.316). It was not restarted on the CPU; run f is the same run on the GPU.

From run e on, Stage 1 (rows 01–10, the feasibility rows) is also reported on its own. Run d on Stage 1 only: 364/560 pits (0.650), macro-F1 0.660, 6/7/8 correct 0.58/0.81/0.59.

**Run f (2026-12-14).** Run e's setup (cosine schedule), run on the RTX 3060 Ti under WSL2 (TensorFlow 2.21, about 8 s per epoch, 200 epochs in about 30 min). `--skip-baseline` was used, so the baseline is not in this log; it does not depend on the CNN and stays at 141/1400, 0.149. Predictions are in `predictions-test-full-f.csv`.

Result: validation is steadier, and test is slightly higher.
- Validation macro-F1, epochs 151–200: mean 0.640, range 0.55–0.69 (run d: mean 0.569, range 0.34–0.69). Epochs 101–150: 0.624, 0.45–0.68 (d: 0.524, 0.25–0.69).
- The best validation score is the same as d (0.690 vs 0.691), and so is the final loss (0.306 vs 0.305).
- Test 0.666 → 0.681 (+14 pits). That gain is small enough that it could be seed noise. 8 improved (140 → 165 correct), 6 fell slightly (152 → 146). The errors moved: 7 called 6 fell (134 → 88), and 7 called 8 rose (54 → 105).
- Daylight and dim improved (0.705 → 0.743, 0.596 → 0.619); lamp fell slightly (0.663 → 0.647).
- Stage 1 only: 381/560 (0.680), macro-F1 0.687, 6/7/8 correct 0.56/0.81/0.69 (d: 0.660).
- Board level is unchanged: 2/45 one-shell-moved boards fixed, 15/15 false alarms.

Reading (from run e's guide): steadier, but the test gain is too small to count, so this sits between the first and second outcomes. The schedule fixed the jumping but did not raise the ceiling: d and f both top out around 0.69 on validation, with a training loss of about 0.30. Keep the cosine schedule (a steadier best-epoch pick) and change the input next: larger crops, so each shell has more pixels.

**Run g (2026-12-14).** Same as f, with one change: **256×256 crops instead of 128×128**. Each pit box is about 370–400 px in the aligned photo, so 128 shrank it about 3× (a shell about 20 px across); 256 shrinks it about 1.5×. The crops are in `dataset/prepared-all-256` (`prepare_dataset.py --size 256`, all four photo folders in one run, commit `29f3206`). Checked against this folder: the same 5,600 pits, the same split and 6/7/8 counts per split, the same labels and conditions, the same RANSAC inlier count for every pit (so identical alignment), and 0 photos rejected. `train_checker_v3.py` now reads the input size from the crops (128 data still builds the run d/f model). Model `full-g.keras`; log and predictions in `dataset/prepared-all-256`. How to read it:
- test clearly above 0.681 (and 7s called 6/8 fall): crop size was a limit; next, try a fifth block (each filter covers less of the pit at 256) or 192 crops to see if less is enough.
- about the same: crop size is not the limit; next, look at the misread natural 7s by eye.
- lower: the 4-block model does not see enough of the pit at 256; try a fifth block before giving up on 256.

Result (GPU, about 17 s per epoch, 200 epochs in about 1 h): **lower**, the third outcome.
- Test 909/1400, macro-F1 **0.609** (f: 0.681). 6/7/8 correct 147/601/161 (f: 146/717/165). The drop is almost all 7s: 7 called 6 rose from 88 to 194.
- Best validation 0.642 at ep 106 (f: 0.690). Validation peaked around epochs 100–150 (mean 0.57) and fell over the last 25 epochs (mean 0.51), while f stayed at 0.64.
- Training loss 1.11 → 0.44 (f: 0.31), so it fit the training pits less well, not more.
- By lighting (accuracy / macro-F1): daylight 0.670 / 0.649, lamp 0.713 / 0.640, dim 0.482 / 0.483. Dim fell the most (f: 0.619).
- Stage 1 only: 352/560, macro-F1 0.633.
- Boards: 1/45 fixed, 15/15 false alarms.

Why: the receptive field. With two 3×3 convs per block and three poolings, each feature at the end of the 4-block model sees about 68×68 px of the crop: about half of a 128 crop, but only about a quarter of a 256 crop. The model then averages these local features (global average pooling), so at 256 each feature sees only one or two shells, never enough of the pit to count it. More detail did not help because the model could no longer see the whole pit at once. A fifth block (one more pooling and two convs) raises the field to about 140 px, about half of a 256 crop, the same share as runs d/f at 128. Next: run h = run g plus a fifth block.

**Run h (2026-12-14).** Same as g (256 crops, cosine schedule), with one change: a **fifth block** (`train_checker_v4.py --fifth-block`). The receptive field grows from about 68 px to about 140 px, about half of a 256 crop, the same share as runs d/f at 128. Run in WSL on the GPU, about 16–17 s per epoch, 200 epochs in about 1 h. Model, log and predictions (`predictions-test-full-h.csv`) are in `dataset/prepared-all-256`.

Result: **better than g, still below f.**
- Test 990/1400, macro-F1 **0.660** (g: 0.609, f: 0.681). 6/7/8 correct 183/672/135 (f: 146/717/165).
- Best validation 0.685 at ep 157 (f: 0.690). Validation, epochs 151–200: mean 0.600, range 0.52–0.69 (g: 0.535, 0.48–0.61; f: 0.640, 0.55–0.69).
- Training loss 1.11 → 0.31, back to f's level (g: 0.44).
- The errors moved towards 6. 6 recall is the best of any run (183/245), but 7 called 6 is high again (171; f: 88, g: 194), and 8 called 7 rose (108; f: 80). 7 called 8 fell (67; f: 105). This looks like a different balance between the classes, not a better model.
- By lighting: dim recovered the most from g (F1 0.483 → 0.579) but is still below f (0.619). Lamp is the only condition slightly above f (0.666 vs 0.647), within noise.
- Stage 1 only: 379/560, macro-F1 0.682, 6/7/8 correct 0.71/0.74/0.59 (f: 0.687).
- Boards: 0/45 fixed, 15/15 false alarms.

Reading: the receptive field explained run g's drop, since the loss and most of the test score came back. But at the same share of the pit seen, 256 crops gave nothing over 128, and each run takes twice as long. Runs d, f and h all top out at about 0.69 validation with a training loss of about 0.30, whatever the depth or crop size, so crop size is not the limit. Keep 128 crops with run f's setup as the base model. Next (from run g's guide): look at the misread natural 7s by eye, to see whether the errors come from the data (labels, occlusion, alignment) rather than the model.

Rule: no pretrained models; train from scratch only.

## Dataset with s05 (2026-12-15)
`dataset/full-s01-s05/pits.csv` is built the same way, joining `prepared-s01` to `prepared-s05` (128 crops). The first 5,600 rows are identical to this folder's `pits.csv`, so the old runs stay reproducible. s05 is a training-only session of all-6 and all-8 boards (rows 26–37: daylight, lamp and dim, 5 shots each, 840 pits) that makes the 6s and 8s less rare in training. Validation and test are unchanged.

| Split | Pits | 6 / 7 / 8 |
|---|---|---|
| train | 3,640 | 895 / 1,850 / 895 |
| validation | 1,400 | unchanged |
| test | 1,400 | 245 / 910 / 245 |

Train is now less skewed toward 7 (6 and 8 each about 25%, up from 17%). To read the effect, retrain run f's setup on this file and compare per-class recall with run f, especially 7 called 6 or 8.

**Run i (2026-12-15).** Run f's setup (`train_checker_v3.py --extra-block --epochs 200 --skip-baseline`, seed 0, GPU), with one change: the training data is `dataset/full-s01-s05/pits.csv`, which adds s05. Model, log and predictions (`predictions-test-full-i.csv`) are in `dataset/full-s01-s05`. About 10 s per epoch (114 steps instead of 88), 200 epochs in about 35 min.

Result: **worse than f.**
- Test 887/1400, macro-F1 **0.618** (f: 0.681). 6/7/8 correct 199/507/181 (f: 146/717/165).
- Best validation 0.669 at ep 129 (f: 0.690). Validation, epochs 151–200: mean 0.634, range 0.59–0.66 (f: 0.640).
- Training loss 1.11 → 0.26, the lowest of any run (f: 0.31).
- 6 and 8 recall rose, but 7s are now called 6 (209; f: 88) or 8 (194; f: 105) far more often.
- By lighting, the drop is almost all daylight: 7 called 6 or 8 went from 78 (f) to 224. Dim improved (F1 0.619 → 0.662) and lamp held level (0.647 → 0.634).
- Rescaling the predicted probabilities back to run f's training class balance (a check, not a new model) gives 953/1400, F1 0.647. That is still below f, so the drop is not just the shift in class balance.
- Boards: 0/45 fixed, 15/15 false alarms.

Reading: s05 is a **shortcut**. Every s05 pit is 6 or 8, never 7, so anything that marks a crop as s05 also tells the model "not 7". The s05 daylight crops have nearly the same colour as the s04 (test) daylight crops (mean RGB 199/178/146 vs 202/180/148, blue/red 0.73 for both), while s01–s03 daylight are cooler or darker. The model learned "looks like s05 daylight → not 7" and applied it to the test 7s. Dim, where s05 looks like every other session (same ISO 3200, 1/4 s), gained from the extra 6s and 8s. Keep run f as the base model. If s05 is used again, it needs 7s in the same sessions and lighting (mixed boards, as in s01–s04), so session look no longer predicts the count.


## New split: s01–s05 pooled (2026-12-15)
`dataset/full-s01-s05-resplit/pits.csv` has the same 6,440 pits as `full-s01-s05`, with a new split. All five sessions are pooled and re-split **by set** (a set is one board setup, with all its 5 shots and 70 crops), so no setup appears in two splits. `split-by-set.csv` lists each set with its old and new split. `labels.csv` is unchanged, so runs c–i stay reproducible.

How it was made: the sets are grouped by stage, lighting and overlap (12 groups). In each group about 20% go to validation, 20% to test and the rest to train (groups of 4 → 2/1/1, 8 → 4/2/2, 10 → 6/2/2, 20 → 12/4/4; the 2 dim stacked sets → 1 train, 1 test). In each lighting, s05 puts one all-6 and one all-8 board in train and one of each in validation and test. Of 5,000 random shuffles, seed 3784 was kept because it gave the most even mix of sessions and of 6/7/8 across the splits.

| Split | Sets | Pits | 6 / 7 / 8 | Daylight / lamp / dim | s01 / s02 / s03 / s04 / s05 |
|---|---|---|---|---|---|
| train | 51 | 3,570 | 715 / 2,140 / 715 | 1,400 / 1,400 / 770 | 910 / 980 / 630 / 630 / 420 |
| validation | 20 | 1,400 | 350 / 770 / 280 | 560 / 560 / 280 | 350 / 350 / 280 / 210 / 210 |
| test | 21 | 1,470 | 305 / 790 / 375 | 560 / 560 / 350 | 420 / 350 / 210 / 280 / 210 |

What changes in the claim: test is now **held-out board setups**, not a held-out session. Every session, including s05, appears in train, so a session-level cue (like the s05 colour shortcut of run i) can no longer hurt the test score, but it can also help it. Scores on this split are not directly comparable with runs c–i (different test pits).

**Run j (2026-12-15).** Run f's setup (`train_checker_v3.py --extra-block --epochs 200 --skip-baseline`, seed 0, GPU) on the **new pooled split** (`dataset/full-s01-s05-resplit`). Model `full-j.keras`, log `train-log-j.txt` and predictions `predictions-test-full-j.csv` are in that folder. About 8–9 s per epoch, 200 epochs in about 30 min. The test set is different from runs c–i (1,470 pits from 21 held-out board setups), so the numbers are not directly comparable.

| Run | Training loss (ep 1 → 200) | Best val macro-F1 | Val ep 151–200 | Test per-pit | Test macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|---|---|---|
| j | 1.11 → 0.29 | 0.754 (ep 122) | mean 0.729, range 0.69–0.75 | 1072/1470 | **0.710** | 251/305, 624/790, 197/375 |

- By lighting (accuracy / macro-F1): daylight 0.762 / 0.749, lamp 0.745 / 0.704, dim 0.651 / 0.631.
- By session (accuracy): s01 0.714, s02 0.731, s03 0.729, s04 0.786, s05 0.681. The s05 boards are not easier than the rest, so the s05 colour cue does not inflate the score here.
- Without the s05 test boards: 929/1260, macro-F1 0.689; 6/7/8 correct 188/235, 624/790, 117/235.
- Main error: 8 called 7 (167 of 375 true 8s). 7 called 6 is next (125).
- Validation is much steadier late than in any earlier run (range 0.69–0.75 over the last 50 epochs).
- Boards: 0/35 fixed, 15/15 false alarms.

Reading: on the pooled split, the model reaches test macro-F1 0.710 and validation about 0.73. That is the best so far, but part of the gain is the easier claim: test is held-out setups from sessions seen in training, not a held-out session. Without s05's boards the score (0.689) is about the same as run f on the old split (0.681). So adding s05 no longer hurts once every session has some sets in each split, but most of the jump comes from the split, not the model. 8s are the weakest class (53% recall), mostly called 7.

**Run k (2026-12-15).** Run j's setup (`--extra-block --epochs 200 --skip-baseline`, seed 0, GPU, pooled split), with one change: `train_checker_v5.py`, which multiplies the class weight for 8 by **1.25**. Model `full-k.keras`, log `train-log-k.txt` and predictions `predictions-test-full-k.csv` are in `dataset/full-s01-s05-resplit`. About 9–10 s per epoch.

**Run l (2026-12-16).** Run k's setup (`train_checker_v6.py --extra-block --skip-baseline`, 200 epochs, seed 0, GPU, 8-weight 1.25), with one change: the **ranking loss** (`--rank-weight 0.25`, 130 moved training photos). The checkpoint is epoch 124 (16/35 validation top pairs, macro-F1 0.746), chosen by top pairs, not by macro-F1. Model `full-l.keras`, log `train-log-l.txt` and predictions `predictions-test-full-l.csv` are in `dataset/full-s01-s05-resplit`. Its training loss includes the ranking term, so it is not comparable with the other runs' loss.

| Run | Training loss (ep 1 → 200) | Best val macro-F1 | Val ep 151–200 | Test per-pit | Test macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|---|---|---|
| j | 1.11 → 0.29 | 0.754 (ep 122) | mean 0.729, range 0.69–0.75 | 1072/1470 | 0.710 | 251/305, 624/790, 197/375 |
| k | 1.20 → 0.31 | 0.767 (ep 170) | mean 0.753, range 0.72–0.77 | 1116/1470 | **0.742** | 222/305, 657/790, 237/375 |
| l | 1.84 → 0.45 (pit + ranking) | 0.756 (ep 187); saved ep 124: 0.746 | mean 0.741, range 0.69–0.76 | 1110/1470 | 0.739 | 215/305, 649/790, 246/375 |

Test by lighting (accuracy / macro-F1) and without the s05 boards:

| Run | Daylight | Lamp | Dim | Without s05 (per-pit, macro-F1) | Without s05: 6 / 7 / 8 |
|---|---|---|---|---|---|
| j | 0.762 / 0.749 | 0.745 / 0.704 | 0.651 / 0.631 | 929/1260, 0.689 | 188/235, 624/790, 117/235 |
| k | 0.798 / 0.781 | 0.755 / 0.715 | 0.703 / 0.696 | 958/1260, 0.713 | 165/235, 657/790, 136/235 |
| l | 0.804 / 0.777 | 0.738 / 0.691 | 0.706 / 0.686 | 953/1260, 0.711 | 161/235, 649/790, 143/235 |

- k by session (accuracy): s01 0.750, s02 0.791, s03 0.719, s04 0.768, s05 0.752. l: s01 0.700, s02 0.823, s03 0.724, s04 0.782, s05 0.748.
- Main errors: k: 8 called 7 (132 of 375 true 8s), then 7 called 6 and 6 called 7 (80 each). l: 8 called 7 (123), 6 called 7 (88), 7 called 6 (72). Run j had 167 eights called 7.
- Boards on test (35 moved, 15 correct), old rules. k: per-pit counts 0/35 fixed, 14/15 false alarms; probability comparison 4/35 fixed, 14/15 false alarms. l: per-pit counts 2/35, 15/15; probability comparison 4/35, 15/15.
- Run l, v6 board rule (thresholds fitted on validation: accept below 1, move above 3, log margin ln 2):

| Split | Exact top pair (moved photos) | Correct boards (15) | Moved boards (35) |
|---|---|---|---|
| validation, each setup held out of threshold fitting | 16/35 (7/7 setups with a hit) | 9 accepted, 6 recount | 4 exact move, 3 wrong instruction, 4 missed move, 24 recount |
| test | 8/35 (4/7 setups with a hit) | 4 accepted, 11 recount | 2 exact move, 1 wrong instruction, 5 missed move, 27 recount |

- In run l, validation top pairs peaked at epochs 111–142 (14–16/35) and fell to 10–11/35 by epoch 200, while macro-F1 kept rising. As the cosine rate falls, the pit loss takes over from the ranking loss.

Reading: the 8-weight (run k) helps. Test macro-F1 rises from 0.710 to 0.742, 8s from 197 to 237 correct, and dim from 0.631 to 0.696, at the cost of some 6s (251 → 222). Without s05 the gain holds (0.689 → 0.713), so it is not an s05 effect. The ranking loss (run l) changes nothing per pit: 6 pits fewer than k out of 1,470, on one seed, is within noise. On boards, the v6 rule never tells the player to move a shell on a correct board (0/15, against 14–15/15 false alarms for the old rules), but it sends 38 of 50 test boards to recount and is wrong on as many boards as it gets right (6 right: 4 accepted, 2 exact moves; 6 wrong: 5 missed moves, 1 wrong instruction). Its validation numbers were optimistic: the checkpoint was picked on validation top pairs and the thresholds were fitted on the same 7 moved setups, and test top pairs halve (16/35 → 8/35). The limit is per-pit accuracy: a board is right only if nearly all 14 pits are, and with about 82% recall on 7s, all 12 unchanged 7s come out right about 0.82¹² ≈ 9% of the time. Run k stays the best pit model. The ranking loss is a negative result; the "recount when unsure" rule is worth keeping as a design for the final checker.

**Run m (2026-12-16).** Run k's setup (8-weight 1.25, 4 blocks, cosine schedule, 200 epochs, seed 0, GPU, pooled split), with one change: **quadrant pooling** (`train_checker_v7.py`). Model `full-m.keras`, log `train-log-m.txt` and predictions `predictions-test-full-m.csv` are in `dataset/full-s01-s05-resplit`. About 9 s per epoch.

| Run | Training loss (ep 1 → 200) | Best val macro-F1 | Val ep 151–200 | Test per-pit | Test macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|---|---|---|
| k | 1.20 → 0.31 | 0.767 (ep 170) | mean 0.753, range 0.72–0.77 | 1116/1470 | 0.742 | 222/305, 657/790, 237/375 |
| m | 1.21 → 0.25 | 0.762 (ep 156) | mean 0.749, range 0.73–0.76 | 1135/1470 | **0.768** | 254/305, 593/790, 288/375 |

| Run | Daylight | Lamp | Dim | Without s05 (per-pit, macro-F1) | Without s05: 6 / 7 / 8 |
|---|---|---|---|---|---|
| m | 0.796 / 0.787 | 0.763 / 0.745 | 0.749 / 0.735 | 959/1260, 0.737 | 191/235, 593/790, 175/235 |

- By session (accuracy): s01 0.717, s02 0.786, s03 0.743, s04 0.811, s05 0.838.
- By overlap (accuracy), k → m: natural 0.797 → 0.765, touching 0.729 → 0.829, stacked 0.648 → 0.710.
- Main errors: 7 called 6 (108), 7 called 8 (89), 8 called 7 (82). Compared with k, 6s and 8s gain and 7s lose (657 → 593).
- Boards on test (old rules): per-pit counts 2/35 fixed, 15/15 false alarms; probability comparison 2/35, 14/15.
- k and m disagree on many pits: m is right and k wrong on 172, k right and m wrong on 153. Resampling the 21 test setups (2,000 draws) gives m − k macro-F1 between −0.008 and +0.054 (95%), so the gain is not proven on one seed.

Reading: quadrant pooling helps where shells touch or stack, the cases where the layout inside the pit matters, and costs some natural 7s. Validation does not confirm the test gain (0.762 vs 0.767), so on one seed m and k are tied. The large disagreement between them means that run-to-run variance is about as large as the effects measured since run j.

**v8 evaluations (2026-12-16).** No new training: `train_checker_v8.py` scores saved checkpoints. All choices were made on validation first; test was scored once, for the two frozen setups. Predictions are in `predictions-{validation,test}-v8-*.csv`, logs in `eval-log-v8-*.txt` (all in `dataset/full-s01-s05-resplit`).

Validation (1,400 pits):

| Setup | Per-pit | Macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|
| m | 1073 | 0.761 | 295 / 563 / 215 |
| m, TTA | 1157 | 0.817 | 308 / 632 / 217 |
| k, TTA | 1137 | 0.794 | 268 / 680 / 189 |
| k + m | 1117 | 0.786 | 300 / 617 / 200 |
| k + m, TTA | 1171 | **0.824** | 299 / 664 / 208 |
| j + k + m, TTA | 1166 | 0.818 | 306 / 665 / 195 |
| k + m, TTA, offsets (+0.1 for 6 and 8) | 1176 | 0.829 | 304 / 661 / 211 |

(Without TTA, m scores 1073 here against 1075 in its training log; GPU non-determinism.) The offsets came out at +0.1 each and gain 5 pits on the same pits they were fitted on, so they were dropped. Frozen: **m with TTA** (best single model) and **k + m with TTA** (best ensemble).

Test (1,470 pits), scored once:

| Setup | Per-pit | Macro-F1 | 6 / 7 / 8 correct | Daylight | Lamp | Dim | Without s05 |
|---|---|---|---|---|---|---|---|
| m (run m) | 1135 | 0.768 | 254 / 593 / 288 | 0.796 / 0.787 | 0.763 / 0.745 | 0.749 / 0.735 | 959/1260, 0.737 |
| m, TTA | 1209 | **0.817** | 260 / 651 / 298 | 0.863 / 0.851 | 0.812 / 0.790 | 0.774 / 0.765 | 1019/1260, 0.782 |
| k + m, TTA | 1210 | 0.815 | 252 / 678 / 280 | 0.864 / 0.856 | 0.821 / 0.795 | 0.760 / 0.751 | 1024/1260, 0.779 |

- m with TTA, by session: s01 0.779, s02 0.829, s03 0.800, s04 0.836, s05 0.905. By overlap: natural 0.838, touching 0.840, stacked 0.724.
- The gain is mostly 7s: 7 called 6 falls from 108 to 68, 7 called 8 from 89 to 71.
- Photos with all 14 pits right: 6/105 (m, TTA), 9/105 (k + m, TTA); run m alone 4/105. Median 2 wrong pits per photo (run m: 3).
- Boards (old rules): m, TTA: per-pit counts 1/35 fixed, 15/15 false alarms; probability comparison 5/35, 14/15. k + m, TTA: 3/35, 15/15; 6/35, 14/15.

Reading: TTA is the largest single gain since batch norm (run d): +0.049 test macro-F1 for m, with no training, and it holds without s05 (0.737 → 0.782). Against the proposed pass mark (macro-F1 ≥ 0.80 and each class ≥ 80% recall), m with TTA passes on macro-F1 (0.817), and its recall is 0.85 for 6, 0.82 for 7 and 0.795 for 8, so 8 is just under. By lighting, only daylight passes macro-F1 0.80 (lamp 0.790, dim 0.765). The model was trained on rotated and flipped crops, but one view still gives a noisy answer, and averaging 8 views removes much of it. With TTA, averaging k and m adds nothing on test (0.815 vs 0.817), although it helped on validation. Board level is still not usable (14–15/15 false alarms), because about 2 pits per photo are still wrong. Use TTA in every evaluation from now on. Next: seeds 1 and 2 of run m (a noise floor, and an ensemble of three m models).

**Seeds of run m (2026-12-16).** Run m's command again with `--seed 1` and `--seed 2` (`full-m-s1.keras`, `full-m-s2.keras`, logs `train-log-m-s1.txt`, `train-log-m-s2.txt`, all in `dataset/full-s01-s05-resplit`). Nothing else changed. They show how much a single run moves with the seed alone. The three-seed ensemble with TTA was picked on validation (0.828 against 0.817 for m with TTA), then scored on test once (`eval-log-v8-m3-tta.txt`, `predictions-test-v8-m3-tta.csv`).

| Setup | Best val macro-F1 | Val with TTA | Test macro-F1 | Daylight / lamp / dim F1 | Without s05 | 6 / 7 / 8 recall |
|---|---|---|---|---|---|---|
| m, seed 0 | 0.762 (ep 156) | 0.817 | 0.768 | 0.787 / 0.745 / 0.735 | 0.737 | 0.83 / 0.75 / 0.77 |
| m, seed 1 | 0.780 (ep 161) | 0.800 | 0.777 | 0.839 / 0.722 / 0.732 | 0.746 | 0.81 / 0.81 / 0.72 |
| m, seed 2 | 0.785 (ep 190) | 0.812 | 0.762 | 0.781 / 0.739 / 0.726 | 0.720 | 0.82 / 0.78 / 0.71 |
| m seed 0, TTA | — | 0.817 | 0.817 | 0.851 / 0.790 / 0.765 | 0.782 | 0.85 / 0.82 / 0.795 |
| m seeds 0–2, TTA | — | 0.828 | **0.819** | 0.860 / 0.790 / 0.749 | 0.784 | 0.86 / 0.84 / 0.76 |

- Test per-pit: seeds 0/1/2 1135/1154/1132; seeds 0–2 with TTA 1214/1470. Validation ep 151–200: seed 1 mean 0.767 (0.72–0.78), seed 2 mean 0.768 (0.72–0.79).
- Seeds 0–2 with TTA, main errors: 8 called 7 (85), 7 called 6 (76), 7 called 8 (47), 6 called 7 (43). Photos with all 14 pits right: 7/105; median 2 wrong pits per photo.
- Boards (old rules): per-pit counts 2/35 fixed, 15/15 false alarms; probability comparison 5/35, 15/15.

Reading:
- **Noise floor.** The seed alone moves test macro-F1 between 0.762 and 0.777 (mean 0.769), and best validation between 0.762 and 0.785. A difference of about 0.02 between two single runs is noise. The seed with the best validation score (seed 2) had the worst test score, so picking among seeds on validation does not work at this resolution.
- **Quadrant pooling (m vs k).** All three m seeds score above run k on test (0.742), by 0.02–0.035, but k has only one seed and m's validation is not clearly higher (0.762–0.785 vs 0.767). It is a small gain at most, mainly on touching and stacked pits.
- **TTA** helps every seed on validation (+0.02 to +0.06). **Ensembling seeds on top of TTA adds nothing on test** (0.817 → 0.819), the same as k + m with TTA (0.815). TTA already removes most of the variance that an ensemble would average out.
- **Plateau.** Every setup with TTA lands at test macro-F1 0.815–0.819, so model averaging is used up as a lever. What stays wrong is the same in all of them: 8s called 7 (8 recall 0.76–0.80, just under the 0.80 mark) and dim (F1 0.75–0.77).
- **Status against the proposed pass marks:** macro-F1 ≥ 0.80 is passed; per-class recall ≥ 0.80 fails only for 8; by lighting, dim and lamp are below 0.80. This is closest to "partly feasible: fails only in dim". Boards are far from usable: the app needs about 98% per pit, and the model is at about 82%.
- Final pit model for now: **run m (seed 0) with TTA**. It scores the same as the three-seed ensemble at a third of the cost; report the ensemble (0.819) as the frozen, validation-picked result.

**Run n (2026-12-16).** Run m's setup (8-weight 1.25, 4 blocks, cosine schedule, 200 epochs, GPU, pooled split) with one change: the **density counting head** (`train_checker_v9.py`). Seeds 0, 1 and 2 (`full-n.keras`, `full-n-s1.keras`, `full-n-s2.keras`; logs `train-log-n*.txt`). About 9–10 s per epoch. The success line was set before training: mean validation macro-F1 with TTA of 0.83 or higher (run m's seeds: 0.817, 0.800, 0.812, mean 0.810), with 8 recall up. Run n passed it on validation, so all three n seeds and run m's seeds 1 and 2 were then scored on test with TTA, to compare the two models at the same seed noise (`eval-log-v8-{n,m}-*-tta.txt`, `predictions-{validation,test}-v8-*-tta.csv`).

| Run, seed | Best val (ep) | Val ep 151–200 | Val with TTA | Val 6 / 7 / 8 correct (TTA) | Test (no TTA) | Test with TTA |
|---|---|---|---|---|---|---|
| n, 0 | 0.826 (134) | mean 0.786, 0.75–0.81 | 0.848 | 333 / 613 / 241 | 0.800 | 0.837 |
| n, 1 | 0.801 (185) | mean 0.777, 0.73–0.80 | 0.838 | 308 / 615 / 255 | 0.817 | 0.853 |
| n, 2 | 0.829 (139) | mean 0.792, 0.73–0.83 | 0.837 | 313 / 600 / 261 | 0.811 | 0.858 |
| m, 0–2 | 0.762–0.785 | mean 0.749–0.768 | 0.800–0.817 | 295–308 / 632–658 / 187–217 | 0.762–0.777 | 0.801–0.817 |

Test with TTA (1,470 pits), each seed:

| Run, seed | Per-pit | Macro-F1 | Daylight / lamp / dim F1 | Without s05 | 6 / 7 / 8 recall | Natural / touching / stacked acc. | 8 called 7 | All 14 right (of 105) |
|---|---|---|---|---|---|---|---|---|
| m, 0 | 1209 | 0.817 | 0.851 / 0.790 / 0.765 | 0.782 | 0.85 / 0.82 / 0.80 | 0.84 / 0.84 / 0.72 | 73 | 6 |
| m, 1 | 1192 | 0.801 | 0.835 / 0.783 / 0.730 | 0.770 | 0.82 / 0.85 / 0.72 | 0.83 / 0.83 / 0.69 | 103 | 5 |
| m, 2 | 1195 | 0.806 | 0.857 / 0.767 / 0.734 | 0.768 | 0.85 / 0.83 / 0.75 | 0.84 / 0.83 / 0.69 | 89 | 8 |
| n, 0 | 1233 | 0.837 | 0.858 / 0.829 / 0.775 | 0.817 | 0.97 / 0.80 / 0.82 | 0.81 / 0.94 / 0.79 | 61 | 15 |
| n, 1 | 1255 | 0.853 | 0.872 / 0.831 / 0.822 | 0.830 | 0.92 / 0.81 / 0.89 | 0.84 / 0.92 / 0.83 | 37 | 15 |
| n, 2 | 1264 | **0.858** | 0.879 / 0.839 / 0.824 | 0.834 | 0.91 / 0.82 / 0.90 | 0.84 / 0.91 / 0.84 | 36 | 18 |

- Mean over seeds, test with TTA: n 0.849, m 0.808, a gap of **+0.041**. Resampling the 21 test setups (2,000 draws, all six models scored on each draw) gives 95% CI +0.015 to +0.072; the gap is 0 or less in 0.15% of draws.
- Main errors for n are now 7s: 7 called 6 (59–116) and 7 called 8 (45–86). 6 called 7 almost disappears (9–26; m 43–54). Seed 0 leans towards 6 (6 recall 0.97, 116 sevens called 6); seeds 1 and 2 are more balanced.
- Boards (old rules): per-pit counts 0–2/35 fixed, 13–15/15 false alarms; probability comparison 1–4/35, 14–15/15. Median 2 wrong pits per photo, as for m.
- Again the seed with the best validation (seed 0) has the lowest test score, so report the three-seed mean, not the best seed.

Reading: the counting head is the first architecture change since batch norm that clearly beats seed noise. With TTA, test macro-F1 rises from 0.808 to 0.849 (mean of three seeds), and validation agrees (0.810 → 0.841). The gain is where counting should help: 8s called 7 fall from 73–103 to 36–61 (8 recall 0.72–0.80 → 0.82–0.90), stacked pits 0.69–0.72 → 0.79–0.84, touching 0.83–0.84 → 0.91–0.94, and dim 0.73–0.77 → 0.78–0.82. Natural pits stay the same (0.81–0.84). Summing a density map makes each extra shell add to the total, while averaging features (runs c–m) does not. Against the proposed pass marks, seeds 1 and 2 pass everything per pit: macro-F1 ≥ 0.80, every class ≥ 0.80 recall, and every lighting ≥ 0.80 F1. Seed 0 misses only on 7 recall (0.796) and dim (0.775). The weak class is now 7, which is the one boards depend on (12 of 14 pits): boards are still not usable, though photos with all 14 pits right rose from 5–8 to 15–18 of 105. Run n is the new base model. Next: look at the density maps (does it put about 1 per shell?), and aim at 7s called 6 or 8.

**Run n density maps (2026-12-17).** `density_maps.py` averages run n's 16×16 density map over the 8 rotations and flips (each turned back first), so its sum is the TTA count c. It writes `counts-<split>-<model>.csv` (c and the nearest count for every pit, in `dataset/full-s01-s05-resplit`) and the figure `progress-report/run-n-density-maps.png` (seed 0, test, 4 random pits per outcome: crop | density overlay). The nearest count to c gives 1230/1470 on test for seed 0 (averaging probabilities in v8: 1233).

Count c by true count (mean ± sd):

| Model | Split | Sharpness s | True 6 | True 7 | True 8 | c within 0.5 of true (6 / 7 / 8) |
|---|---|---|---|---|---|---|
| n, seed 0 | test | 2.37 | 5.88 ± 0.38 | 6.87 ± 0.40 | 7.89 ± 0.50 | 0.85 / 0.80 / 0.74 |
| n, seed 0 | validation | 2.37 | 5.92 ± 0.35 | 6.89 ± 0.41 | 7.95 ± 0.43 | 0.85 / 0.80 / 0.78 |
| n, seed 1 | validation | 2.91 | 6.11 ± 0.35 | 7.06 ± 0.42 | 8.05 ± 0.40 | 0.83 / 0.80 / 0.80 |
| n, seed 2 | validation | 2.76 | 6.11 ± 0.34 | 7.09 ± 0.42 | 8.09 ± 0.40 | 0.85 / 0.78 / 0.81 |

- c is in shell units: the means are 1.0–1.06 apart from one class to the next, although training only ever saw the three class labels.
- The density sits on the shells, never on the wood of the pit. But it is **not one blob per shell**: a light layer covers every shell, with hot spots where shells touch or overlap in the middle of the pile. The model counts by shell area plus a correction for crowding, not by finding each shell.
- The errors in the figure fit this: 8s called 7 are tight piles where shells hide each other (less visible area); 7s called 6 also have shells under others; 7s called 8 are often loose piles of large or bright shells.
- Each seed has a small bias (seed 0 counts about 0.1 low, which is why it calls 115 test 7s a 6; seeds 1 and 2 count about 0.06–0.1 high). The bias is small next to the spread: the sd is about 0.4 shells for every class, and with sd 0.4 only about 80% of pits land within 0.5 of the truth, which is the per-class recall seen. A shift fitted on validation would gain little.

Reading: what limits run n now is how precise the count is (sd about 0.4), not bias between classes. Per-pit accuracy of 98% (the app-level bar) needs the sd to fall to about 0.2. Fixing the bias will not get there; ways to make the count sharper are larger crops with the counting head (more pixels per shell, which run g/h could not use with pooling), or more training pits of tight and stacked piles.

## Run o: counting head on 256 crops (2026-12-17)
`dataset/full-s01-s05-resplit-256/pits.csv` is the pooled split with 256 crops: s01–s04 from `prepared-all-256`, s05 from the new `prepared-s05-256` (`prepare_dataset.py labels.csv calibration.json dataset/prepared-s05-256 --photos dataset/IS2-Dataset-S05 --size 256`, 60 photos, 0 rejected). All columns except `image` are identical to `full-s01-s05-resplit/pits.csv`. 10 of the 60 s05 photos have a RANSAC inlier count 1–2 off the 128 run (e.g. 201 vs 200), which is RANSAC's run-to-run noise, not a different alignment.

**Run o.** Run n (`train_checker_v9.py`, seeds 0, 1 and 2, GPU) with one change: **256 crops** (density map 32×32, one cell = 8 px of the 256 crop). About 20 s per epoch, about 70 min per seed. Models `full-o*.keras`, logs `train-log-o*.txt`, predictions, `eval-log-v8-o*-tta-val.txt`, `density-log-o*-val.txt` and `counts-validation-full-o*.csv` are in `dataset/full-s01-s05-resplit-256`. Set before training: better if mean validation macro-F1 with TTA is 0.86 or higher with a count sd clearly below run n's 0.4; 0.83–0.86 a tie; below 0.83 worse.

| Run, seed | Training loss (ep 1 → 200) | Best val (ep) | Val ep 151–200 | Val with TTA | Test (no TTA) | Count sd on validation (6 / 7 / 8) |
|---|---|---|---|---|---|---|
| n, 0–2 | 3.04 → 0.23–0.28 | 0.801–0.829 | mean 0.777–0.792 | 0.837–0.848 | 0.800–0.817 | 0.34–0.35 / 0.41–0.42 / 0.40–0.43 |
| o, 0 | 2.71 → 0.45 | 0.732 (ep 175) | mean 0.713, range 0.67–0.73 | 0.765 | 0.699 | 0.50 / 0.57 / 0.54 |
| o, 1 | 2.03 → 0.48 | 0.709 (ep 195) | mean 0.692, range 0.68–0.71 | 0.727 | 0.681 | 0.51 / 0.60 / 0.58 |
| o, 2 | 1.98 → 0.46 | 0.716 (ep 199) | mean 0.696, range 0.64–0.72 | 0.743 | 0.714 | 0.49 / 0.59 / 0.57 |

- Mean over seeds: validation with TTA 0.745 (n 0.841), test without TTA 0.698 (n 0.809). Test was not scored with TTA: validation already decided.
- Validation with TTA, 6 / 7 / 8 correct: seed 0 308/520/243, seed 1 305/473/236, seed 2 305/494/240 (n: 308–333 / 600–615 / 241–261). The loss is almost all in 7s: 6s and 8s stay level with n, while 7 recall falls from about 0.79 to 0.61–0.68, split between 7 called 6 and 7 called 8.
- Mean c is close to the truth (5.90–5.97 / 6.95–7.01 / 8.08–8.13), so there is no bias; learned sharpness s 1.49–1.62 (n: 2.4–2.9), because the count is noisier.
- The density maps at 256 are spiky: several small hot spots per shell, mostly on edges and on the seams where shells touch, and a little on the wood near the rim. At 128 the mass covered each shell evenly.

Reading: **worse** on all three seeds: validation with TTA 0.727–0.765 against 0.837–0.848, a gap of about 0.10 in the means, ten times the seed noise. The count is less precise (sd 0.49–0.60 against 0.34–0.43), and the training loss stays at 0.45–0.48, the same underfit as run g (0.44). Same cause as run g: with four blocks each feature sees about 68 px, which at 256 is less than one shell (shells are about 40×60 px), so the head counts shell edges and seams, and their number depends on how the pile lies. Larger crops do not help the counting head with this backbone. Run n stays the base model.

## OpenCV baseline on the pooled split, against the final model (2026-12-18)
`src/baseline_opencv.py dataset/full-s01-s05-resplit --cnn <run n TTA test predictions, seeds 0–2>`. Log `eval-log-baseline.txt`, per-pit predictions `predictions-test-baseline.csv` (baseline and the three run n seeds side by side), both in `dataset/full-s01-s05-resplit`. The baseline is unchanged from `train_checker_v5.py` (grayscale threshold, connected components, minimum blob area; grid search on train + validation, then frozen). No CNN is loaded; run n's numbers come from the v8 TTA files, so they are the same as in the run n table.

Fitted settings: threshold 190, shells brighter than the threshold, minimum area 80 px (train + validation 550/4970, macro-F1 0.162).

| Method (test, 1,470 pits) | Per-pit | Macro-F1 | Daylight / lamp / dim F1 | 6 / 7 / 8 recall | Boards fixed / false alarms |
|---|---|---|---|---|---|
| OpenCV baseline | 145 | 0.154 | 0.239 / 0.129 / 0.000 | 0.12 / 0.09 / 0.09 | 0/35, 15/15 (50/50 unsupported) |
| Run n + TTA, seed 0 | 1233 | 0.837 | 0.858 / 0.829 / 0.775 | 0.97 / 0.80 / 0.82 | 1/35, 15/15 |
| Run n + TTA, seed 1 | 1255 | 0.853 | 0.872 / 0.831 / 0.822 | 0.91 / 0.81 / 0.89 | see run n |
| Run n + TTA, seed 2 | 1264 | 0.858 | 0.879 / 0.839 / 0.824 | 0.91 / 0.82 / 0.90 | see run n |

- Gap, mean of the three seeds minus baseline: **+0.695** macro-F1 (0.849 vs 0.154). Resampling the 21 test setups (2,000 draws, all methods scored on each draw): 95% CI +0.636 to +0.742; never 0 or less.
- The baseline mostly undercounts: 948 of 1,470 test pits get fewer than 6 regions (457 get 0), because touching shells merge into one region and dim or lamp-lit shells fall below the fixed threshold (dim 0/350). It overcounts 117 pits (>8) where bright rim or specular spots split off.
- Same picture as Phase 1 (141/1400, 0.149), so the baseline does not depend on which split is used.

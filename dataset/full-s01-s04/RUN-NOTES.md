# Full dataset (s01–s04): run notes

The first model runs on the real split. Each run changes one thing from the run before it, so the effect of each change can be read on its own.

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
| `train_checker_v3.py` | Copy of `train_checker_v2.py` (same model). Adds a **learning-rate schedule**: `ReduceLROnPlateau` on the training loss. Starts at 0.001 (Adam default), halves after 10 epochs with no improvement, minimum 0.00001. The log prints a line each time the rate is cut. | run e |

## Runs (2026-12-12, seed 0, CPU; run c about 10 s per epoch, run d about 50 s)

| Run | Script and flags | Model | Log | Training loss (ep 1 → 200) | Best val macro-F1 | Test per-pit | Test macro-F1 | 6 / 7 / 8 correct |
|---|---|---|---|---|---|---|---|---|
| c | `train_checker.py --extra-block --epochs 200` (augmentation on) | `full-c.keras` | `train-log-c.txt` | 1.10 → 0.80 (flat until ~ep 30) | 0.550 (ep 158) | 835/1400 | 0.549 | 142/245, 560/910, 133/245 |
| d | `train_checker_v2.py --extra-block --epochs 200` (augmentation on) | `full-d.keras` | `train-log-d.txt` | 1.12 → 0.30 (no flat start; still falling) | 0.691 (ep 148) | 1014/1400 | 0.666 | 152/245, 722/910, 140/245 |
| e | `train_checker_v3.py --extra-block --epochs 200` (augmentation on) | `full-e.keras` | `train-log-e.txt` | running | | | | |

Test by lighting (accuracy / macro-F1):

| Run | Daylight | Lamp | Dim |
|---|---|---|---|
| c | 0.646 / 0.613 | 0.598 / 0.552 | 0.493 / 0.427 |
| d | 0.752 / 0.705 | 0.738 / 0.663 | 0.643 / 0.596 |

The OpenCV baseline scored 141/1400 (macro-F1 0.149; dim 0/280).

**Run c.** This is the best pilot setup, run on the full dataset. It beats the pilot (0.506 → 0.549), so the extra data helped. It still underfits: the loss is 0.80 at epoch 200, and every lighting condition is far below the 0.80 pass mark. At board level it is not usable yet: 0/45 one-shell-moved boards fixed and 15/15 false alarms. Dim is the weakest condition (8s only 27% correct). But daylight is only 0.61 too, so the model is the bottleneck, not the dim data. No s03/s04 dim reshoot for now.

**Run d.** Same as c, but with batch norm and two convs per block. The goal is to make training fit better (a lower loss, no long flat start). How to read it:
- loss well below 0.80 and test above 0.549: training was the bottleneck; tune the learning rate or epochs next.
- loss falls but test does not improve: it is memorizing; add stronger augmentation or dropout next.
- loss still stuck: try larger crops from the originals next.

Result: the first outcome. The loss fell from 1.12 to 0.30, with no flat start (0.84 by epoch 25, which run c only reached at epoch 150). Test went from 0.549 to 0.666, and every lighting condition improved: daylight 0.61 → 0.71, lamp 0.55 → 0.66, dim 0.43 → 0.60. 6 and 8 are almost never swapped (6→8: 0; 8→6: 1). Errors are still mostly 6 or 8 called 7, and 7 called 6 (134). Board level is still not usable: 2/45 one-shell-moved boards fixed and 15/15 false alarms, because one wrong pit out of 14 is enough to raise an alarm. Validation jumps a lot from epoch to epoch (0.1–0.69), and the loss was still falling at epoch 200. Each epoch takes about 50 s (run c: 10 s), so the full run takes about 2.8 h. Dim is still the weakest condition, but it is only about 0.07–0.11 behind lamp, and all three are below the 0.80 mark. Still no s03/s04 dim reshoot.

**Run e.** Same as d, plus the learning-rate schedule. In run d, validation macro-F1 jumped between 0.1 and 0.69, and the loss was still falling at epoch 200. Lowering the rate when training stalls should make epochs steadier and let the model settle. How to read it:
- validation steadier and test above 0.666: keep the schedule; next, try more epochs or bigger crops.
- validation steadier but test about the same: the schedule is not the limit; next, try larger crops (more detail per shell) or more data.
- test lower: the rate was cut too early (watch when the cuts happen in the log); next, try a longer patience.

Rule: no pretrained models; train from scratch only.

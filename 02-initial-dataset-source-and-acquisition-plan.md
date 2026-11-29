# 02. Initial Dataset Source and Acquisition Plan

**Initial dataset source.** I collect original overhead photographs of one physical sungka board and its 98 shells, which I already have. Photographing the board directly lets me verify how many shells are in each pit by hand, including shells that partly cover one another. Every photo shows the **whole board** and is taken by hand, without a tripod. The preparation script aligns each photo to one reference board photo and then crops the 14 small pits from it, so the training crops look exactly like the crops the app will see. The two end stores are excluded.

**Planned examples.** Every pit of every photo holds six, seven or eight shells, and every board uses all 98 shells. `labels.csv` is the shot list: it fixes in advance the count for every pit of every photo, along with its lighting and overlap condition.

| Board type | Stage | Pits with 6 | Pits with 7 | Pits with 8 | Photos |
|---|---|---:|---:|---:|---:|
| Mixed counts (feasibility test) | 1 | 5 | 4 | 5 | 4 sessions × 10 = 40 |
| Seven in every pit | 2 | 0 | 14 | 0 | 4 sessions × 3 = 12 |
| One shell moved between two pits | 2 | 1 | 12 | 1 | 4 sessions × 12 = 48 |

**Sessions and splits.** Each session is one sitting with the board set up again from scratch. Each board is photographed several times (five shots per shot-list row in s01), named `s01-01-1.jpg` … `s01-01-5.jpg`. These near-duplicate shots always stay in the same split. Whole sessions go to one split: s01 and s02 for training, s03 for validation and s04 for testing. All 14 pits of a photo stay in the same split.

**Alignment instead of a fixed camera.** The photos are hand-held, so the board shifts, scales and rotates slightly between shots (in s01 by up to about one pit width). The 14 pit boxes are marked once on a reference photo (`calibrate.py`). `prepare_dataset.py` matches SIFT features on the board between each photo and the reference, fits a RANSAC homography and warps the photo onto the reference before cropping. A photo with too few matching features or an implausible board shape is skipped and listed in `rejected.csv`. Contact sheets of every aligned board with its boxes (`check/`) are reviewed before training.

**Stage 1: Small dataset feasibility test (instructor's recommendation)**

A CNN needs enough varied examples. Before collecting the setup dataset, I test whether a whole-board photo carries enough visual information to separate six, seven and eight shells in each pit. A board with five pits of six, four of seven and five of eight uses exactly 98 shells and gives 14 labeled crops per photo, about one third per class. Forty photos give 560 crops (200 sixes, 160 sevens, 200 eights).

1. In each session, take 10 photos, one per row of the shot list: under each of three lighting conditions (daylight from a window, an overhead lamp, dim light), take two photos with the shells settling together naturally and one with shells stacked so some are partly hidden. Take one additional **off-center** photo with the phone noticeably shifted or tilted, to test the alignment.
2. Before each photo, fill every pit with the count in the shot list, then check each pit by recounting it. Drop the shells in naturally and arrange them according to the overlap condition.
3. Train the simple three-class CNN on s01–s02, select the epoch on s03, and report on s04: the 3 × 3 confusion matrix and the accuracy for each lighting, overlap and position condition.
4. **Decision.** If the CNN separates the three classes on s04, continue to Stage 2. If one condition fails (for example, dim light or heavily stacked shells), report it and fix the capture setup (lamp, camera height) before Stage 2.

**Stage 2: Setup dataset (the case the app is designed for)**

1. **Use the same sessions.** Take the Stage 2 photos in the same sitting as Stage 1. The reference pit boxes apply to every session because each photo is aligned first.
2. **Photograph 15 boards per session.** Start each block of five photos from seven shells in every pit and photograph it. Then follow the shot list, moving one shell from the listed pit to the other listed pit, photographing, and moving it back. The 12 moves per session cover top→top, top→bottom, bottom→top and bottom→bottom. Before each photo, lift and drop the shells in every pit so the arrangement changes but the counts do not. Lighting changes every five photos.
3. **Verify the labels.** The shot list is the label file. If a photo deviates from its row, correct the row before moving on. Retake blurred or clipped shots and delete the bad ones on the phone. Each photo is named after its shot-list row (`s01-01-1.jpg`), which links it to its counts.
4. **Final model.** Train on both stages of s01–s02 and evaluate on s04. Mixed boards are scored per pit. Correct and moved-shell boards are also scored as whole boards: successful correction, false-alarm and unsupported-pattern rates.

**Planned dataset output.** I will retain each verified full-board photo with its count record. For model training, the preparation script will align each photo to the reference, crop each small pit and resize it to fit a padded 128 × 128 RGB image. Each crop will remain linked to its parent photo so I can score whether the checker identified both affected pits on the same board.

**Privacy and permissions.** I will take the photos myself, frame only the board and shells, and review each image for identifying details. I will keep originals in project storage and submit reviewed, metadata-stripped images. If I publish the dataset, I will specify the license.

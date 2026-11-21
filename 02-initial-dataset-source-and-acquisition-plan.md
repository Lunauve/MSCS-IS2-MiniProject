# 02. Initial Dataset Source and Acquisition Plan

**Initial dataset source.** I will collect original overhead photographs of one physical sungka board and its 98 shells. Each photograph will show the board before the first move. Photographing the board directly lets me verify how many shells are in each pit by hand, including shells that partly cover one another. Board selection and photo collection are pending.

**Planned examples.** Each photograph will document one independently arranged setup and provide 14 labeled pit images, one for each small pit. The two end stores will be excluded. Both setup types use all 98 shells.

| Setup to photograph | Pits with 6 shells | Pits with 7 shells | Pits with 8 shells |
|---|---:|---:|---:|
| Seven shells in every small pit | 0 | 14 | 0 |
| One shell moved from one small pit to another | 1 | 12 | 1 |

**Acquisition procedure**

1. **Check visibility.** Take trial photos of one pit containing six, seven and eight shells in several arrangements. Count the visible shells in each trial photo, then compare that count with the recorded physical count. Use the trial to choose the lighting and camera height before collecting full-board photos.
2. **Photograph fresh setups.** Mark the board position and fix the camera overhead so both rows are visible in the same orientation. Collect both setup types in every session. For misplaced-shell examples, rotate the source and destination across the 14 pits so either error can occur in either row. Rearrange the shells for each new example.
3. **Record and verify the labels.** For each photo, record its filename, capture session and 14 hand counts. Read each row from left to right, using T1 through T7 for the top row and B1 through B7 for the bottom row. Before disturbing the board, verify the counts against the physical setup. Retain one clear photo per arrangement. Retake blurred or clipped shots and retain naturally overlapping shells when their counts are verified.
4. **Reserve independent evaluation sessions.** Assign whole sessions to training, validation or test and keep all 14 pits from each photo together. For the final test, reset the camera to its marked position and photograph fresh setups. Track the number of boards of each type and the counts per class in each split. Each moved-shell setup adds just one six-shell and one eight-shell example, so prioritize these setups while retaining correctly arranged boards to measure false alarms.

**Planned dataset output.** I will retain each verified full-board photo with its count record. For model training, the preparation script will crop each small pit and resize it to fit a padded 128 × 128 RGB image. Each crop will remain linked to its parent photo so I can score whether the checker identified both affected pits on the same board.

**Privacy and permissions.** I will take the photos myself, frame only the board and shells, and review each image for identifying details. I will keep originals in project storage and submit reviewed, metadata-stripped images. If I publish the dataset, I will specify the license.

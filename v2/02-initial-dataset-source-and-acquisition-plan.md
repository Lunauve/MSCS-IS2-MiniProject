# Dataset and acquisition plan

Collect original photos of one set with a fixed overhead camera. First photograph the white and black kings and queens on each of their two squares. Inspect the cropped tiles at the model's 64×64 resolution. If a crown and cross are indistinguishable, adjust lighting or select a more visually distinctive set before collecting the dataset.

Aim for four capture sessions of 20 independently arranged boards each. Reserve the fourth session for testing. In each session include correct setups, white-only swaps, black-only swaps, simultaneous swaps, and empty squares on both ranks. Stage pieces on both light and dark squares so square color alone cannot predict the class. Vary piece rotation and placement within the square. Keep adjacent pieces present as they would be during a game.

Use a unique filename per photo. Record the true labels during setup. Paths are relative to the CSV. This example row describes a white swap with Black correctly set up.

```csv
image,session,split,d1,e1,d8,e8
photos/s01-003.jpg,s01,train,king,queen,queen,king
```

Use exactly `king`, `queen`, or `empty`. All photos and repeated views of a setup belong to one session. Assign whole sessions to `train` or `test` before cropping individual squares. Keep the test photos untouched during development. Record who took the photos and whether permission was given for class submission. Frame only the board.

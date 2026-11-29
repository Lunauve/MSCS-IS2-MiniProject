# Detecting king and queen setup errors from chessboard photos

A player sets up a physical chessboard, takes one photo, and gets a correction such as “Swap the pieces on d1 and e1.” This prototype checks the king and queen starting squares for both sides. It assumes each side has its own pieces and that each inspected square holds a king, a queen, or nothing. It identifies piece type only. A player must check piece colors and the rest of the board separately.

## Run the prototype

From this folder, install the dependencies with `python -m pip install -r requirements.txt`.

1. Photograph the board from directly above with White nearest the bottom and a1 at bottom left. Crop each image tightly to the outer edges of the 8×8 playing grid. Keep the board edges parallel to the image and leave the frame and coordinate markers outside the crop. Use at least 256 pixels per side.
2. Copy `labels-template.csv` to `labels.csv`. Add one row per photo following the [capture plan](02-initial-dataset-source-and-acquisition-plan.md).
3. Run `python checker.py train labels.csv`. This trains the classifier, saves `chess-model.npy`, and prints results for the held-out session.
4. Run `python checker.py check photos/demo.jpg` using your own fresh, cropped photo. The terminal lists all four predictions and the suggested corrections.

The folder includes a reproducible training procedure. Real board photos, a fitted model for the physical set, and measured performance are pending collection.

## Proposal

- [Problem and objectives](01-problem-identification.md)
- [Dataset and acquisition plan](02-initial-dataset-source-and-acquisition-plan.md)
- [Model and evaluation](03-proposed-ml-dl-approach.md)
- [Workflow and live demonstration](04-initial-system-concept-and-workflow-diagram.md)

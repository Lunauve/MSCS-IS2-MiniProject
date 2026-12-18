# 03. Proposed ML/DL Approach and Algorithm

**Model choice.** The Sungka Setup Checker will use a small convolutional neural network (CNN) to classify each small pit as holding six, seven or eight shells. The camera and board positions are fixed, so the same model can examine all 14 pits one at a time. Training requires only the hand-verified count for each pit. I can collect these labels while setting up the board, even when two shells touch and their outlines are difficult to trace in the photo.

**Proposed architecture.** I will implement the classifier in Python with Keras. Each input will be a 128 × 128 RGB pit crop prepared as described in [Section 02](02-initial-dataset-source-and-acquisition-plan.md), with pixel values scaled to the range 0–1. Two convolutional blocks will use 16 and 32 filters respectively, each with a 3 × 3 kernel, ReLU activation and 2 × 2 max pooling. These filters can learn visual cues such as shell edges and gaps. A final convolution with 64 filters and ReLU activation, followed by global average pooling, will summarize those cues across the pit. A three-unit softmax layer will produce one score per count. The highest-scoring class will determine the predicted count.

**Start simple.** This is the simplest CNN I expect to work: three convolutional layers and no pretrained backbone. I will first train it on the Stage 1 mixed-count feasibility photos ([Section 02](02-initial-dataset-source-and-acquisition-plan.md)) to see whether it can tell six, seven and eight shells apart at all. Only if it clearly cannot, for example if six and seven stay confused under good lighting, will I add complexity such as another convolutional block or higher input resolution. Each change will be compared against this starting model on the same held-out photos.

**Robustness to capture conditions.** During training, crops are randomly flipped and rotated (the count does not depend on orientation), shifted slightly (about 5%, to handle a slightly off-center photo or crop) and varied in brightness and contrast (to handle lighting changes). These augmentations do not replace real variation, so the dataset still includes deliberately different lighting, overlap and placement. Results are reported separately for each condition.

**Training and model selection.** Train on pit crops from the training sessions using Adam and weighted cross-entropy. Compute class weights from the training labels in inverse proportion to their frequencies. A board with a misplaced shell still contains 12 correctly filled pits, so an unweighted loss would give most of its influence to seven-shell examples. After each epoch, measure macro-F1 on the validation sessions and keep the weights from the best epoch. Macro-F1 gives the six-, seven- and eight-shell classes equal weight when selecting the model.

**Checking a board.** Apply the same alignment, cropping and scaling steps to a new overhead photo. Classify the 14 small pits, keeping each prediction paired with its row and pit number. The system is built for one shell moved between two pits, so it applies one of three decision rules to the 14 predictions:

| Predicted pattern | Output |
|---|---|
| All 14 pits are seven | "Setup looks correct." |
| Exactly one six and exactly one eight, all others seven | Mark the six with "Add one shell" and the eight with "Remove one shell". For example, if T2 is six and B5 is eight: "Move one shell from B5 to T2." |
| Anything else | "Outside the supported case (one shell moved). Please recount the marked pits by hand." The unusual pits are highlighted, but no correction is suggested. |

The third rule stops the checker from inventing a fix for a configuration it was not designed to diagnose. Each pit is still classified independently, so a correctly arranged board can pass without any flags.

**Baseline comparison.** An OpenCV baseline will threshold each pit crop to separate visible shells from the board, discard small specks and count the connected foreground regions. Set the threshold and minimum region size using training and validation images, then freeze them. Compare the raw region count with the verified count. For board-level scoring, the baseline's raw counts go through the same three decision rules, so a pit counted as five (for example, two touching shells merged into one region) makes that board "outside the supported case". This preserves the real consequence of merged outlines.

**Evaluation.** Run both methods on the same fresh, held-out capture session and compare their predictions with the hand counts. Report each result with its numerator and denominator.

| Measure | How it will be scored |
|---|---|
| Per-pit accuracy | Pits with the exact verified count divided by all test pits. Also report accuracy separately for true counts of six, seven and eight so that missed setup errors are visible. |
| Successful correction rate | Misplaced-shell boards with both exact adjustments and no other flags divided by all misplaced-shell boards. |
| False-alarm rate | Correctly arranged boards with at least one flagged pit divided by all correctly arranged boards. |
| Unsupported-pattern rate | Boards whose predictions fall outside the supported case divided by all test boards. These are counted as failures, not as successes. |

Review misclassified pit images alongside their verified counts, especially where shells overlap. A fully hidden shell may leave no visible cue in an overhead photo. Training and testing are pending, so performance on this board remains an open question. The Stage 1 feasibility test answers the first question: whether a pit crop from a whole-board photo carries enough information to separate the three classes.

**Implementation.** `calibrate.py` marks the 14 pit boxes once on a reference board photo, `name_photos.py` gives the phone photos their planned names, `prepare_dataset.py` aligns each photo to the reference (SIFT features and a RANSAC homography), then crops and pads the pits (`--stage 1` for the feasibility test), and `train_checker.py` trains the CNN and the OpenCV baseline and prints the measures above.

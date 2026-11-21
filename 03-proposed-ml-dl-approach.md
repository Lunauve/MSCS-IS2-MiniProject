# 03. Proposed ML/DL Approach and Algorithm

**Model choice.** The Sungka Setup Checker will use a small convolutional neural network (CNN) to classify each small pit as holding six, seven or eight shells. The camera and board positions are fixed, so the same model can examine all 14 pits one at a time. Training requires only the hand-verified count for each pit. I can collect these labels while setting up the board, even when two shells touch and their outlines are difficult to trace in the photo.

**Proposed architecture.** I will implement the classifier in Python with Keras. Each input will be a 128 × 128 RGB pit crop prepared as described in [Section 02](02-initial-dataset-source-and-acquisition-plan.md), with pixel values scaled to the range 0–1. Two convolutional blocks will use 16 and 32 filters respectively, each with a 3 × 3 kernel, ReLU activation and 2 × 2 max pooling. These filters can learn visual cues such as shell edges and gaps. A final convolution with 64 filters and ReLU activation, followed by global average pooling, will summarize those cues across the pit. A three-unit softmax layer will produce one score per count. The highest-scoring class will determine the predicted count.

**Training and model selection.** Train on pit crops from the training sessions using Adam and weighted cross-entropy. Compute class weights from the training labels in inverse proportion to their frequencies. A board with a misplaced shell still contains 12 correctly filled pits, so an unweighted loss would give most of its influence to seven-shell examples. After each epoch, measure macro-F1 on the validation sessions and keep the weights from the best epoch. Macro-F1 gives the six-, seven- and eight-shell classes equal weight when selecting the model.

**Checking a board.** Apply the same orientation, cropping and scaling steps to a new overhead photo. Classify the 14 small pits, keeping each prediction paired with its row and pit number. Mark a predicted six with “Add one shell” and a predicted eight with “Remove one shell.” Leave a predicted seven unmarked. For example, if T2 is classified as six and B5 as eight, the player should move one shell from B5 to T2. Each pit is scored independently so a correctly arranged board can pass without any flags.

**Baseline comparison.** An OpenCV baseline will threshold each pit crop to separate visible shells from the board, discard small specks and count the connected foreground regions. Set the threshold and minimum region size using training and validation images, then freeze them. Compare the raw region count with the verified count. For board-level scoring, a count below seven calls for adding the difference, and a count above seven calls for removing the difference. This preserves errors such as two touching shells merging into one region.

**Evaluation.** Run both methods on the same fresh, held-out capture session and compare their predictions with the hand counts. Report each result with its numerator and denominator.

| Measure | How it will be scored |
|---|---|
| Per-pit accuracy | Pits with the exact verified count divided by all test pits. Also report accuracy separately for true counts of six, seven and eight so that missed setup errors are visible. |
| Successful correction rate | Misplaced-shell boards with both exact adjustments and no other flags divided by all misplaced-shell boards. |
| False-alarm rate | Correctly arranged boards with at least one flagged pit divided by all correctly arranged boards. |

Review misclassified pit images alongside their verified counts, especially where shells overlap. A fully hidden shell may leave no visible cue in an overhead photo. Photo collection, training and testing are pending, so performance on this board remains an open question.

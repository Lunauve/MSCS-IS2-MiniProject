# Model and evaluation

The program extracts d1, e1, d8, and e8 from the cropped board and resizes each tile to 64×64 grayscale pixels. Histograms of oriented gradients describe outlines such as the king's cross and the queen's crown. A nearest-centroid classifier learns the average gradient descriptor for each label from manually identified tiles. It predicts the label whose average is closest in Euclidean distance. This design can train on a CPU and uses the fixed camera geometry to keep square localization simple.

The classifier receives the tile features only. After prediction, the program uses square coordinates to determine the expected piece. An exchanged pair produces one swap instruction. Any other mismatch gets a placement instruction. A confident-looking output can still be wrong when glare hides a crown or a tall neighboring piece enters the crop.

Use the same held-out photos for the classifier and a baseline that always predicts the normal starting position. Report their per-square accuracy. Read the classifier's confusion matrix for king–queen mix-ups, count photos with all four labels correct, and report false alarms divided by the number of correctly staged photos. Include raw counts so a small test set is visible. Results apply to the photographed set and setup conditions.

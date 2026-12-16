"""Run N: run M's setup with a density counting head instead of pooling and a dense layer.

The last block's features go through a 1x1 convolution with softplus, giving a density map that
is zero or more everywhere. Its sum over the pit is the predicted count c, so each extra shell has
to add to the total. Class k (6, 7 or 8) scores -s (c - k)^2, with the sharpness s learned, so the
outputs are still p6, p7 and p8, and training, checkpoint choice and evaluation are the same as v5.
"""

import argparse
from pathlib import Path

import keras
import numpy as np
from keras import layers, ops

from train_checker_v5 import COUNTS, build_model, main


@keras.saving.register_keras_serializable(package="sungka")
class CountScores(layers.Layer):
    """Sum a density map to a count c and score each class k as -s (c - k)^2."""

    def build(self, input_shape):
        # s = exp(log_sharpness) stays positive; it starts at 1.
        self.log_sharpness = self.add_weight(shape=(), initializer="zeros", name="log_sharpness")

    def call(self, density):
        count = ops.sum(density, axis=(1, 2))  # (batch, 1)
        targets = ops.convert_to_tensor(COUNTS, dtype=count.dtype)
        return -ops.exp(self.log_sharpness) * ops.square(count - targets)


def build_density_model(augment=True, extra_block=False, size=128, fifth_block=False,
                        quadrant_pooling=False):
    # Same augmentation and convolution blocks as run M (built in the same order, so the same
    # seed gives the same starting weights); only the pooling and the dense layer are replaced.
    backbone = build_model(augment, extra_block, size, fifth_block).layers[:-2]
    side = size // 2 ** (4 if fifth_block else 3 if extra_block else 2)
    # Start every cell at 7 / side^2 so the summed count starts at about 7.
    start = float(np.log(np.expm1(7 / side ** 2)))
    return keras.Sequential([
        keras.Input((size, size, 3)),
        *backbone,
        layers.Conv2D(1, 1, activation="softplus", name="density",
                      bias_initializer=keras.initializers.Constant(start)),
        CountScores(name="count_scores"),
        layers.Softmax(),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path, help="prepared dataset containing pits.csv")
    parser.add_argument("--model", type=Path, help="checkpoint path (default: full-n.keras in the dataset)")
    parser.add_argument("--evaluate-model", type=Path, help="evaluate a saved model on validation and exit")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    main(args.prepared, args.model or args.prepared / "full-n.keras", args.epochs, args.seed,
         augment=True, extra_block=True, baseline=False, board_metrics=False,
         evaluate_model=args.evaluate_model, build=build_density_model)

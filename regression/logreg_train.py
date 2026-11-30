"""logreg_train.py: train a one-vs-all logistic regression with gradient descent.

Usage: python regression/logreg_train.py datasets/dataset_train.csv
         [--optimizer batch|sgd|minibatch] [--lr 0.1] [--epochs 1000]
         [--batch-size 32] [--output weights.json] [--holdout 0.2]
Output: a weights file used by logreg_predict.py

--holdout 0.2 keeps 20% of the training students aside, trains on the other 80%
and prints the accuracy on the 20%: the only way to check the 98% target
ourselves, since dataset_test.csv has no labels. Train without it for the final
weights so that every student is used.

Bonus: stochastic gradient descent and/or mini-batch gradient descent.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from common.dataset import load_csv
from regression.evaluate import accuracy
from regression.logreg_predict import predict_houses
from regression.model_io import save_model
from regression.optimizers import OPTIMIZERS
from regression.preprocessing import (
    FEATURES, HOUSES, fit_scaling, one_vs_all_labels, to_matrix, transform,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the one-vs-all Sorting Hat.")
    parser.add_argument("dataset", help="path to dataset_train.csv")
    parser.add_argument("--optimizer", choices=sorted(OPTIMIZERS), default="batch")
    parser.add_argument("--lr", type=float,
                        help="learning rate (alpha); default: batch 0.1, minibatch 0.05, sgd 0.01")
    parser.add_argument("--epochs", type=int,
                        help="passes over the data; default: batch 1000, minibatch 100, sgd 50")
    parser.add_argument("--batch-size", type=int, default=32, help="mini-batch only")
    parser.add_argument("--output", default="weights.json")
    parser.add_argument("--holdout", type=float, default=0.0,
                        help="fraction of students kept aside to measure accuracy")
    parser.add_argument("--seed", type=int, default=42, help="seed for the holdout split")
    args = parser.parse_args()
    if not 0.0 <= args.holdout < 1.0:
        parser.error("--holdout must be in [0, 1)")
    for name in ("lr", "epochs", "batch_size"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error("--{} must be positive".format(name.replace("_", "-")))
    return args


def train(rows, args):
    """Fit the scaling on `rows`, then one binary classifier per house."""
    scaling = fit_scaling(rows, FEATURES)
    X = transform(to_matrix(rows, FEATURES), scaling)
    labels = [row["Hogwarts House"] for row in rows]
    optimize = OPTIMIZERS[args.optimizer]
    # Only pass --lr / --epochs when given, so each optimizer keeps its own defaults.
    options = {"batch_size": args.batch_size, "seed": args.seed}
    if args.lr is not None:
        options["lr"] = args.lr
    if args.epochs is not None:
        options["epochs"] = args.epochs

    weights = {}
    for house in HOUSES:
        y = one_vs_all_labels(labels, house)
        theta, history = optimize(X, y, **options)
        weights[house] = theta.tolist()
        print("{:<11} cost {:.4f} -> {:.4f}".format(house, history[0], history[-1]))
    return {"features": FEATURES, "scaling": scaling, "houses": weights}


def main() -> int:
    args = parse_args()
    try:
        rows = load_csv(args.dataset)
        missing = [f for f in FEATURES if rows and f not in rows[0]]
        if missing:
            raise ValueError("dataset lacks feature(s): {}".format(", ".join(missing)))
        # Students without a house cannot teach anything: drop them.
        rows = [row for row in rows if row.get("Hogwarts House") in HOUSES]
        if not rows:
            raise ValueError("no labelled students in {}".format(args.dataset))

        validation = []
        if args.holdout > 0:
            order = np.random.default_rng(args.seed).permutation(len(rows))
            cut = int(len(rows) * (1 - args.holdout))
            validation = [rows[i] for i in order[cut:]]
            rows = [rows[i] for i in order[:cut]]

        model = train(rows, args)
        save_model(args.output, model)
    except (OSError, ValueError) as error:
        print("logreg_train: {}".format(error), file=sys.stderr)
        return 1
    except NotImplementedError as error:
        print("logreg_train: {}".format(error), file=sys.stderr)
        return 1

    print("Trained on {} students, weights saved to {}".format(len(rows), args.output))
    if validation:
        truth = [row["Hogwarts House"] for row in validation]
        score = accuracy(predict_houses(validation, model), truth)
        print("Holdout accuracy on {} students: {:.2%}".format(len(validation), score))
    return 0


if __name__ == "__main__":
    sys.exit(main())

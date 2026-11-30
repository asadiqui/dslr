"""logreg_predict.py — predict the Hogwarts house of every student in the test set.

Usage: python regression/logreg_predict.py datasets/dataset_test.csv weights.json
Output: houses.csv, formatted exactly as "Index,Hogwarts House"

Owner: Hiba Chokri
"""

import csv
import pathlib
import sys
from typing import Any, Dict, List, Sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from common.dataset import Row, load_csv
from regression.logistic import hypothesis
from regression.model_io import load_model
from regression.preprocessing import to_matrix, transform

OUTPUT = "houses.csv"


def predict_houses(rows: Sequence[Row], model: Dict[str, Any]) -> List[str]:
    """One-vs-all prediction: the house whose classifier is the most confident.

    The rows are prepared with the TRAINING mean/std stored in the model,
    never with statistics of the rows being predicted.
    """
    X = transform(to_matrix(rows, model["features"]), model["scaling"])
    names = list(model["houses"])
    # One vector of probabilities per house, each of shape (m,).
    probabilities = [hypothesis(X, np.array(model["houses"][name])) for name in names]

    predictions: List[str] = []
    for i in range(X.shape[0]):
        # Pick the house with the highest probability, by hand (no max/argmax helper).
        best = 0
        for k in range(1, len(names)):
            if probabilities[k][i] > probabilities[best][i]:
                best = k
        predictions.append(names[best])
    return predictions


def write_houses(path: str, indexes: Sequence[int], predictions: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["Index", "Hogwarts House"])
        for index, house in zip(indexes, predictions):
            writer.writerow([index, house])


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: python regression/logreg_predict.py <dataset_test.csv> <weights.json>",
              file=sys.stderr)
        return 1
    try:
        model = load_model(sys.argv[2])
        rows = load_csv(sys.argv[1])
        if not rows:
            raise ValueError("test dataset is empty")
        missing = [f for f in model["features"] if f not in rows[0]]
        if missing:
            raise ValueError("test dataset lacks feature(s): {}".format(", ".join(missing)))
        indexes = [int(row["Index"]) for row in rows]
        predictions = predict_houses(rows, model)
        write_houses(OUTPUT, indexes, predictions)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print("logreg_predict: {}".format(error), file=sys.stderr)
        return 1
    print("Predictions for {} students written to {}".format(len(predictions), OUTPUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

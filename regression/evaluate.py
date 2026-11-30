"""evaluate.py — accuracy of a houses.csv against the true houses.

Usage: python regression/evaluate.py houses.csv <truth.csv>

Both files need "Index" and "Hogwarts House" columns; rows are matched by Index.
dataset_test.csv has no labels, so to check the 98% target yourself use
`logreg_train.py --holdout 0.2`, which uses the accuracy() function below.
The evaluators use sklearn.metrics.accuracy_score: same formula
(correct predictions / total), and you may cross-check with sklearn.

Owner: Hiba Chokri
"""

import csv
import pathlib
import sys
from typing import Dict, Sequence

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))


def accuracy(predictions: Sequence[str], truth: Sequence[str]) -> float:
    """Fraction of students whose predicted house is the true one."""
    if len(predictions) != len(truth) or not truth:
        raise ValueError("need the same, non-zero number of predictions and labels")
    correct = 0
    for predicted, actual in zip(predictions, truth):
        if predicted == actual:
            correct += 1
    return correct / len(truth)


def read_houses(path: str) -> Dict[str, str]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"Index", "Hogwarts House"} <= set(reader.fieldnames):
            raise ValueError("{} needs 'Index' and 'Hogwarts House' columns".format(path))
        return {row["Index"]: row["Hogwarts House"] for row in reader}


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: python regression/evaluate.py <houses.csv> <truth.csv>", file=sys.stderr)
        return 1
    try:
        predicted = read_houses(sys.argv[1])
        truth = read_houses(sys.argv[2])
        if set(predicted) != set(truth):
            raise ValueError("the two files do not contain the same Index values")
        indexes = sorted(truth, key=int)
        score = accuracy([predicted[i] for i in indexes], [truth[i] for i in indexes])
    except (OSError, ValueError) as error:
        print("evaluate: {}".format(error), file=sys.stderr)
        return 1
    print("Accuracy: {:.2%} ({} students)".format(score, len(indexes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

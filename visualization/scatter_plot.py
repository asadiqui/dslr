"""scatter_plot.py — what are the two features that are similar?

Owner: Abdellah Sadiqui
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd

from common.dataset import default_dataset, load_csv, numerical_columns


def most_similar_pair(frame, columns):
    correlations = frame[columns].corr(method="pearson")
    best_pair = (columns[0], columns[1])
    best_score = -1.0
    for left_index, left in enumerate(columns):
        for right in columns[left_index + 1 :]:
            score = abs(correlations.loc[left, right])
            if pd.isna(score):
                continue
            if score > best_score:
                best_pair = (left, right)
                best_score = score
    return best_pair, best_score


def main() -> int:
    path = sys.argv[1] if len(sys.argv) == 2 else default_dataset()
    if len(sys.argv) > 2:
        print("usage: python visualization/scatter_plot.py [dataset.csv]", file=sys.stderr)
        return 1
    try:
        rows = load_csv(path)
        columns = numerical_columns(rows)
        if len(columns) < 2:
            raise ValueError("dataset needs at least two numerical features")
        frame = pd.DataFrame(rows)
        (left, right), score = most_similar_pair(frame, columns)
    except (OSError, ValueError) as error:
        print("scatter_plot: {}".format(error), file=sys.stderr)
        return 1

    frame.plot.scatter(
        x=left,
        y=right,
        alpha=0.55,
        s=14,
        figsize=(9, 7),
        title="Most similar features",
    )
    print("Most similar features: {} and {} (correlation {:.4f})".format(left, right, score))
    plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())

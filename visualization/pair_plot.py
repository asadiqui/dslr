"""pair_plot.py — pair plot / scatter plot matrix of the features.

From this visualization: which features will be used for the logistic regression?

Owner: Abdellah Sadiqui
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common.dataset import (
    default_dataset,
    group_values,
    houses,
    load_csv,
    numerical_columns,
)
from common.stats import mean, standard_deviation


def feature_separation(rows, column, house_names):
    """Rank features by between-house mean distance relative to spread."""
    """House averages should be different, students within each house should have similar scores."""
    groups = [
        data
        for house in house_names
        if (data := group_values(rows, column, house))
    ]
    if len(groups) < 2:
        return 0.0
    centers = [mean(data) for data in groups]
    overall = mean(centers)
    between = 0.0
    within = 0.0
    for center in centers:
        between += (center - overall) ** 2
    for data in groups:
        within += standard_deviation(data)
    return between / (within + 1e-12)


def ranked_features(rows, columns, house_names):
    """Return every feature ordered by its separation score."""
    return sorted(
        (
            (feature_separation(rows, column, house_names), column)
            for column in columns
        ),
        reverse=True,
    )


# def selected_features(rows, columns, house_names, limit=4):
#     return [column for _, column in ranked_features(rows, columns, house_names)[:limit]]


def main() -> int:
    path = sys.argv[1] if len(sys.argv) == 2 else default_dataset()
    if len(sys.argv) > 2:
        print("usage: python visualization/pair_plot.py [dataset.csv]", file=sys.stderr)
        return 1
    try:
        rows = load_csv(path)
        columns = numerical_columns(rows)
        house_names = houses(rows)
        ranking = ranked_features(rows, columns, house_names)
        regression_features = [column for _, column in ranking[:4]] # top 4
        if not columns or not regression_features:
            raise ValueError("dataset needs numerical features and house labels")
    except (OSError, ValueError) as error:
        print("pair_plot: {}".format(error), file=sys.stderr)
        return 1

    frame = pd.DataFrame(rows)
    grid = sns.pairplot(frame, vars=columns, hue="Hogwarts House", corner=True)
    grid.fig.suptitle("Numerical features by Hogwarts house", y=1.02)
    print(
        "Recommended features for regression: {}".format(
            ", ".join(regression_features)
        )
    )
    print("All feature rankings (higher score means better separation):")
    for rank, (score, column) in enumerate(ranking, 1):
        print("{:>2}. {:<35} {:.6f}".format(rank, column, score))
    plt.show()
    return 0


if __name__ == "__main__":
    main()

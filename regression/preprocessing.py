"""Turn raw CSV rows into the X matrix the model expects.

The SAME transformation must be applied at train and predict time, using
statistics computed on the TRAINING set only. That is why fit_scaling() returns
parameters that get saved in the weights file, and transform() reuses them.

CSV loading comes from common/dataset.py and mean/std from common/stats.py
(hand-written by the analysis part), so the whole project shares one implementation.
"""

from typing import Dict, List, Sequence

import numpy as np

from common.dataset import Row, values
from common.stats import mean, standard_deviation

HOUSES = ["Gryffindor", "Hufflepuff", "Ravenclaw", "Slytherin"]

# How these were chosen:
#   1. drop courses with no signal (histogram): Care of Magical Creatures, Arithmancy
#   2. drop duplicates (scatter plot): Defense Against the Dark Arts = -Astronomy / 100
#   3. rank the rest by a unit-free separation score:
#        variance of the 4 house means / average variance inside each house
#   4. add courses from the top until holdout accuracy stops improving: that is after 5
# Holdout accuracy over 20 random 80/20 splits: mean 98.25% (top 6+ gives the same).
# Keep in sync with the selection printed by visualization/pair_plot.py.
FEATURES: List[str] = [
    "Astronomy",
    "Divination",
    "Charms",
    "Ancient Runes",
    "Flying",
]


def to_matrix(rows: Sequence[Row], features: Sequence[str]) -> np.ndarray:
    """(m, n) float matrix of the chosen features, NaN where a score is missing."""
    data = np.full((len(rows), len(features)), np.nan)
    for i, row in enumerate(rows):
        for j, feature in enumerate(features):
            value = row.get(feature)
            if isinstance(value, (int, float)):
                data[i, j] = value
    return data


def fit_scaling(rows: Sequence[Row], features: Sequence[str]) -> Dict[str, List[float]]:
    """Per feature, the training mean (fills NaNs, centers) and std (rescales).

    values() skips missing cells, so the stats are computed on known scores only.
    """
    means: List[float] = []
    stds: List[float] = []
    for feature in features:
        known = values(rows, feature)
        if not known:
            raise ValueError("feature has no values in the training set: {}".format(feature))
        means.append(mean(known))
        std = standard_deviation(known)
        stds.append(std if std > 0 else 1.0)  # constant column: avoid dividing by 0
    return {"mean": means, "std": stds}


def transform(data: np.ndarray, scaling: Dict[str, List[float]]) -> np.ndarray:
    """1. replace NaN by the training mean of its column
       2. standardize: (x - mean) / std  -> every feature centered on 0, spread ~1
       3. prepend a column of ones (bias)  -> (m, n+1) matrix
    """
    means = np.array(scaling["mean"])
    stds = np.array(scaling["std"])
    filled = np.where(np.isnan(data), means, data)
    scaled = (filled - means) / stds
    return np.hstack([np.ones((scaled.shape[0], 1)), scaled])


def one_vs_all_labels(houses: Sequence[str], house: str) -> np.ndarray:
    """y vector for the binary classifier of `house`: 1.0 where it matches, else 0.0."""
    return np.array([1.0 if h == house else 0.0 for h in houses])

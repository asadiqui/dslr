"""Sanity checks for the regression math. Run from the repo root: python -m pytest tests/"""

import pathlib
import sys
import warnings

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from regression.logistic import cost, gradient, sigmoid
from regression.optimizers import batch_gd


def toy_problem(seed=0):
    rng = np.random.default_rng(seed)
    X = np.hstack([np.ones((50, 1)), rng.normal(size=(50, 3))])
    y = (X[:, 1] + 0.5 * X[:, 2] > 0).astype(float)
    return X, y


def test_sigmoid_values():
    assert sigmoid(np.array([0.0]))[0] == 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # an overflow warning would fail the test
        extremes = sigmoid(np.array([-1000.0, 1000.0]))
    assert extremes[0] < 1e-200 and extremes[1] == 1.0


def test_gradient_check():
    """The analytic gradient must match the slope measured numerically on J."""
    X, y = toy_problem()
    theta = np.random.default_rng(1).normal(size=X.shape[1])
    eps = 1e-6
    for j in range(len(theta)):
        step = np.zeros_like(theta)
        step[j] = eps
        numeric = (cost(X, y, theta + step) - cost(X, y, theta - step)) / (2 * eps)
        assert abs(numeric - gradient(X, y, theta)[j]) < 1e-6


def test_cost_decreases():
    X, y = toy_problem()
    _, history = batch_gd(X, y, lr=0.1, epochs=200)
    assert all(later <= earlier + 1e-12 for earlier, later in zip(history, history[1:]))
    assert history[-1] < history[0] / 2

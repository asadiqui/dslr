"""The math of logistic regression (see the subject's annex VIII.1).

Conventions used everywhere in this package:
  X     : (m, n+1) matrix, one row per student, first column is all ones (bias term)
  y     : (m,) vector of 0/1 labels (1 = "belongs to this house")
  theta : (n+1,) weight vector, theta[0] is the bias

numpy matrix operations (dot, exp, log) are fine here; the "no helper doing the
job" rule targets statistics like mean/std/percentile, which live in common/stats.py.
"""

import numpy as np

# Keeps log() away from log(0) = -inf when a probability is exactly 0 or 1.
EPSILON = 1e-15


def sigmoid(z: np.ndarray) -> np.ndarray:
    """g(z) = 1 / (1 + e^-z), squashes any real number into (0, 1).

    z is clipped because np.exp(1000) overflows to inf; beyond |z| = 500 the
    result is already 0 or 1 to machine precision, so clipping changes nothing.
    """
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def hypothesis(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """h_theta(x) = g(theta^T x) for every row of X at once -> (m,) probabilities.

    X @ theta computes theta^T x_i for every student i in one matrix product.
    """
    return sigmoid(X @ theta)


def cost(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """J(theta) = -1/m * sum( y*log(h) + (1-y)*log(1-h) )   (log-loss).

    For a student with y=1 only the first term counts: -log(h), huge when h -> 0.
    For y=0 only the second term counts: -log(1-h), huge when h -> 1.
    """
    m = X.shape[0]
    h = np.clip(hypothesis(X, theta), EPSILON, 1.0 - EPSILON)
    return float(-(y @ np.log(h) + (1.0 - y) @ np.log(1.0 - h)) / m)


def gradient(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """dJ/dtheta_j = 1/m * sum_i( (h(x_i) - y_i) * x_ij ) for every j at once.

    (h - y) is the error of each student; X.T @ errors sums error * feature_j
    over all students, for every feature j, in a single matrix product.
    """
    m = X.shape[0]
    errors = hypothesis(X, theta) - y
    return X.T @ errors / m

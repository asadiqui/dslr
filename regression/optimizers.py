"""Optimizers that minimize J(theta) for ONE binary classifier.

All three share the same update rule  theta := theta - lr * gradient(...);
they only differ in how many rows are used to compute each gradient:

  batch_gd       all m rows per step                 (MANDATORY - must be perfect first)
  stochastic_gd  1 row per step, rows shuffled every epoch       (bonus)
  mini_batch_gd  batch_size rows per step, shuffled every epoch  (bonus)

Each function returns (theta, history) where history is the cost per epoch,
so you can print / plot convergence and compare optimizers at the defense.
"""

from typing import List, Optional, Tuple

import numpy as np

from regression.logistic import cost, gradient


def batch_gd(X: np.ndarray, y: np.ndarray, lr: float = 0.1, epochs: int = 1000,
             **_: object) -> Tuple[np.ndarray, List[float]]:
    """Classic gradient descent: every step looks at all m students.

    One epoch = one update here, because the whole dataset is used per step.
    """
    theta = np.zeros(X.shape[1])
    history: List[float] = []
    for _epoch in range(epochs):
        theta = theta - lr * gradient(X, y, theta)
        history.append(cost(X, y, theta))
    return theta, history


def mini_batch_gd(X: np.ndarray, y: np.ndarray, lr: float = 0.05, epochs: int = 100,
                  batch_size: int = 32, seed: Optional[int] = 42, **_: object
                  ) -> Tuple[np.ndarray, List[float]]:
    """Gradient descent on small chunks: one update per batch of `batch_size` students.

    Every epoch the students are shuffled, so the batches differ from one epoch
    to the next (otherwise the same order would bias the updates). One epoch
    = one pass over all students = ceil(m / batch_size) updates.
    The cost is recorded once per epoch on the whole dataset, for comparison
    with batch_gd.
    """
    m = X.shape[0]
    rng = np.random.default_rng(seed)
    theta = np.zeros(X.shape[1])
    history: List[float] = []
    for _epoch in range(epochs):
        order = rng.permutation(m)
        for start in range(0, m, batch_size):
            batch = order[start:start + batch_size]
            theta = theta - lr * gradient(X[batch], y[batch], theta)
        history.append(cost(X, y, theta))
    return theta, history


def stochastic_gd(X: np.ndarray, y: np.ndarray, lr: float = 0.01, epochs: int = 50,
                  seed: Optional[int] = 42, **_: object) -> Tuple[np.ndarray, List[float]]:
    """Gradient descent one student at a time: m noisy updates per epoch.

    This is mini-batch gradient descent with batch_size = 1. Each step is cheap
    but follows a single student, so the path to the minimum is noisy; a smaller
    learning rate than batch_gd keeps that noise under control.
    """
    return mini_batch_gd(X, y, lr=lr, epochs=epochs, batch_size=1, seed=seed)


OPTIMIZERS = {
    "batch": batch_gd,
    "sgd": stochastic_gd,
    "minibatch": mini_batch_gd,
}

"""Save / load the weights file shared by logreg_train.py and logreg_predict.py.

Format (JSON):
{
  "features": ["Astronomy", "Herbology", ...],      order matters
  "scaling":  {"mean": [...], "std": [...]},        training-set stats, same order
  "houses":   {"Gryffindor": [theta0, theta1, ...], ...}
}
"""

import json
from typing import Any, Dict


def save_model(path: str, model: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(model, handle, indent=2)
        handle.write("\n")


def load_model(path: str) -> Dict[str, Any]:
    """Read the weights file and check it is consistent before anyone uses it."""
    with open(path, encoding="utf-8") as handle:
        try:
            model = json.load(handle)
        except json.JSONDecodeError as error:
            raise ValueError("weights file is not valid JSON: {}".format(error))

    if not isinstance(model, dict):
        raise ValueError("weights file must contain a JSON object")
    for key in ("features", "scaling", "houses"):
        if key not in model:
            raise ValueError("weights file is missing '{}'".format(key))

    n = len(model["features"])
    if n == 0:
        raise ValueError("weights file lists no features")
    for key in ("mean", "std"):
        if len(model["scaling"].get(key, [])) != n:
            raise ValueError("scaling '{}' must have {} values".format(key, n))
    if not model["houses"]:
        raise ValueError("weights file contains no house")
    for house, theta in model["houses"].items():
        if len(theta) != n + 1:
            raise ValueError("'{}' needs {} weights (bias + features)".format(house, n + 1))
    return model

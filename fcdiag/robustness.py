"""Robustness coefficient from Yu et al., J. Energy Chemistry 96 (2024) 544-558."""
import numpy as np


def robustness_coefficient(errors, accuracies, c=0.5):
    """Weighted mean accuracy over error levels, with weights c ** error.

    `errors` and `accuracies` are fractions, so 10 % noise is 0.10. Small
    errors weigh a little more than large ones. The best possible score is 1.
    """
    weights = c ** np.asarray(errors, dtype=float)
    return float(np.sum(weights * np.asarray(accuracies)) / np.sum(weights))

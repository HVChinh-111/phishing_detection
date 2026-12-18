"""Split Mondrian prediction sets for the two URL classes."""
import math

import numpy as np

ALPHAS = (.01, .05, .10)


def fit_quantiles(scores, labels, alpha):
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between zero and one")
    scores, labels = np.asarray(scores), np.asarray(labels)
    quantiles = {}
    for label, nonconformity in [(0, scores), (1, 1 - scores)]:
        values = nonconformity[labels == label]
        if not values.size:
            raise ValueError(f"No calibration samples for class {label}")
        rank = math.ceil((len(values) + 1) * (1 - alpha))
        quantiles[label] = 1.0 if rank > len(values) else float(
            np.quantile(values, rank / len(values), method="higher"))
    return quantiles


def prediction_sets(scores, quantiles):
    scores = np.asarray(scores)
    return np.column_stack((scores <= quantiles[0], 1 - scores <= quantiles[1]))


def assess_sets(labels, included):
    labels = np.asarray(labels)
    sizes = included.sum(axis=1)
    covered = included[np.arange(len(labels)), labels]
    return dict(set_coverage=float(covered.mean()),
                coverage_0=float(covered[labels == 0].mean()) if (labels == 0).any() else None,
                coverage_1=float(covered[labels == 1].mean()) if (labels == 1).any() else None,
                uncertain=float((sizes != 1).mean()), empty=int((sizes == 0).sum()),
                average_set_size=float(sizes.mean()))

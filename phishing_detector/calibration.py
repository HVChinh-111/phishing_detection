"""Score calibration with held-out, domain-disjoint data."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

METHODS = ("raw", "platt", "isotonic")


def validation_halves(labels, groups, seed):
    first, second = next(StratifiedGroupKFold(2, shuffle=True, random_state=seed).split(labels, labels, groups))
    assert set(groups[first]).isdisjoint(groups[second])
    if len(set(labels[first])) != 2 or len(set(labels[second])) != 2:
        raise ValueError("Both validation halves need both classes")
    return first, second


def logit(scores):
    p = np.clip(np.asarray(scores, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(method, scores, labels):
    if method == "raw":
        return {"method": method}
    if method == "platt":
        model = LogisticRegression().fit(logit(scores), labels)
        if model.coef_[0, 0] <= 0:
            return {"method": method, "constant": float(np.mean(labels))}
        return {"method": method, "model": model}
    if method == "isotonic":
        model = IsotonicRegression(out_of_bounds="clip").fit(scores, labels)
        return {"method": method, "model": model}
    raise ValueError(f"Unknown calibration method: {method}")


def calibrated_scores(calibrator, scores):
    scores = np.asarray(scores, dtype=float)
    if calibrator is None or calibrator["method"] == "raw":
        return scores
    if calibrator["method"] == "isotonic":
        return calibrator["model"].predict(scores)
    if "constant" in calibrator:
        return np.full(scores.shape, calibrator["constant"])
    return calibrator["model"].predict_proba(logit(scores))[:, 1]


def reliability(labels, scores, n_bins=15, equal_count=False):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if not len(labels):
        raise ValueError("Calibration metrics require at least one example")
    if equal_count:
        bins = np.array_split(np.argsort(scores, kind="stable"), n_bins)
    else:
        assignments = np.minimum((scores * n_bins).astype(int), n_bins - 1)
        bins = [np.flatnonzero(assignments == b) for b in range(n_bins)]
    return [dict(bin=b, n=len(indices), score=float(scores[indices].mean()),
                 observed=float(labels[indices].mean()))
            for b, indices in enumerate(bins) if len(indices)]


def ece(labels, scores, n_bins=15, equal_count=False):
    return sum(row["n"] * abs(row["score"] - row["observed"])
               for row in reliability(labels, scores, n_bins, equal_count)) / len(labels)

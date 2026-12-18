"""CPU model factories. Class weights are computed from the current fit fold."""
from collections import Counter

from .training import models

FAMILIES = ("HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost")


def positive_weight(labels):
    counts = Counter(labels)
    if not counts[0] or not counts[1]:
        raise ValueError("Training requires both classes")
    return counts[0] / counts[1]


def make_model(family, labels, seed, threads, params=None):
    params = {} if params is None else params
    if family == "HistGradientBoosting":
        return models(seed)[family].set_params(**params)
    if family == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            tree_method="hist", device="cpu", n_jobs=threads, random_state=seed,
            scale_pos_weight=positive_weight(labels), **params,
        )
    if family == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            class_weight="balanced", subsample_freq=1, verbosity=-1, device_type="cpu",
            n_jobs=threads, random_state=seed, **params,
        )
    if family == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            auto_class_weights="Balanced", verbose=0, task_type="CPU",
            thread_count=threads, random_seed=seed, allow_writing_files=False, **params,
        )
    raise ValueError(f"Unknown boosting family: {family}")

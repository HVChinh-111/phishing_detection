"""Optuna search within train, using group-disjoint validation folds."""
from pathlib import Path

import optuna
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from .boosting_models import make_model
from .training import proba


def parameters(trial, family):
    suggest = trial.suggest_float
    integer = trial.suggest_int
    if family == "HistGradientBoosting":
        return dict(max_iter=integer("max_iter", 100, 600),
                    learning_rate=suggest("learning_rate", .03, .3, log=True),
                    max_leaf_nodes=integer("max_leaf_nodes", 15, 127),
                    min_samples_leaf=integer("min_samples_leaf", 10, 100),
                    l2_regularization=suggest("l2_regularization", 0, 10))
    if family == "CatBoost":
        return dict(iterations=integer("iterations", 200, 800),
                    depth=integer("depth", 4, 10),
                    learning_rate=suggest("learning_rate", .03, .3, log=True),
                    l2_leaf_reg=suggest("l2_leaf_reg", 1, 20),
                    random_strength=suggest("random_strength", 0, 5),
                    bagging_temperature=suggest("bagging_temperature", 0, 3))
    params = dict(n_estimators=integer("n_estimators", 100, 600 if family == "XGBoost" else 800),
                  learning_rate=suggest("learning_rate", .02, .3, log=True),
                  subsample=suggest("subsample", .6, 1),
                  colsample_bytree=suggest("colsample_bytree", .5, 1),
                  reg_lambda=suggest("reg_lambda", .1, 20, log=True),
                  reg_alpha=suggest("reg_alpha", .001, 5, log=True))
    if family == "XGBoost":
        return dict(params, max_depth=integer("max_depth", 3, 10),
                    min_child_weight=suggest("min_child_weight", 1, 20, log=True),
                    gamma=suggest("gamma", 0, 5))
    return dict(params, num_leaves=integer("num_leaves", 15, 255, log=True),
                min_child_samples=integer("min_child_samples", 10, 100))


def tune(family, features, labels, groups, output, study_name, seed, threads, trials, timeout):
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(features, labels, groups))
    for train, validation in folds:
        assert set(groups[train]).isdisjoint(groups[validation])
        if len(set(labels[train])) != 2 or len(set(labels[validation])) != 2:
            raise ValueError("Each search fold needs both classes")

    def objective(trial):
        params = parameters(trial, family)
        scores = []
        for step, (train, validation) in enumerate(folds):
            model = make_model(family, labels[train], seed, threads, params)
            model.fit(features.iloc[train], labels[train])
            scores.append(average_precision_score(labels[validation], proba(model, features.iloc[validation])))
            trial.report(sum(scores) / len(scores), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return sum(scores) / len(scores)

    storage = "sqlite:///" + Path(output, "optuna.sqlite3").resolve().as_posix()
    study = optuna.create_study(
        study_name=study_name, storage=storage, load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, max(1, trials // 2))),
        pruner=optuna.pruners.MedianPruner(),
    )
    remaining = trials - len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,
                                                      optuna.trial.TrialState.PRUNED)))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, timeout=timeout, n_jobs=1, gc_after_trial=True)
    return study

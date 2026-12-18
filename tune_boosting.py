"""Tune boosting in train and evaluate the frozen configurations."""
import argparse
from pathlib import Path
import shutil
from time import perf_counter

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from threadpoolctl import threadpool_limits

from phishing_detector.boosting_models import FAMILIES, make_model
from phishing_detector.experiments import (
    BASELINE, SEED, datasets, other_source, study_prefix, url_latency_ms, versions, write_json,
)
from phishing_detector.features import feature_frame
from phishing_detector.training import evaluate, models, proba, split, threshold
from phishing_detector.tune_boosting import tune


def get_model(config, labels, seed, threads):
    name, family, params = config
    if name == BASELINE or (name not in FAMILIES and params is None):
        model = models(seed)[name]
        if name == "RandomForest":
            model.set_params(n_jobs=threads)
        return model
    return make_model(family, labels, seed, threads, params)


def bundle(model, config, features, cutoff, source, info):
    return dict(model=model, model_name=config[0], source=source, threshold=cutoff,
                features=list(features), seed=SEED, psl_backend=info["psl_backend"],
                sklearn_version=info["scikit-learn"], library_versions=info, tuned_params=config[2] or {})


def paired_bootstrap(groups, labels, scores, n_bootstrap):
    _, indices = np.unique(groups, return_inverse=True)
    n_groups = int(indices.max()) + 1
    rng = np.random.default_rng(SEED)
    results = []
    for repeat in range(n_bootstrap):
        weights = np.bincount(rng.integers(n_groups, size=n_groups), minlength=n_groups)[indices]
        if np.unique(labels[weights > 0]).size != 2:
            continue
        for role, (values, cutoff) in scores.items():
            results.append(dict(replicate=repeat, role=role,
                                ap=average_precision_score(labels, values, sample_weight=weights),
                                f1=f1_score(labels, values >= cutoff, sample_weight=weights, zero_division=0)))
    samples = pd.DataFrame(results)
    if samples.empty:
        raise RuntimeError("No bootstrap replicate contained both classes")
    summary = []
    for name in ("ap", "f1"):
        values = samples.pivot(index="replicate", columns="role", values=name)
        values["winner_minus_baseline"] = values.winner - values.baseline
        for role in values:
            low, high = values[role].quantile([.025, .975])
            summary.append(dict(metric=name, role=role, low=low, high=high, replicates=len(values)))
    return summary


def stability(frame, features, labels, configs, seed42, threads):
    rows = [dict(seed=SEED, role=role, **seed42[role]) for role in configs]
    for seed in range(43, 47):
        train, validation, test = split(frame, seed)
        reused = {}
        for role, config in configs.items():
            name = config[0]
            if name not in reused:
                model = get_model(config, labels[train], seed, threads)
                model.fit(features.iloc[train], labels[train])
                cutoff = threshold(labels[validation], proba(model, features.iloc[validation]))
                result = evaluate(labels[test], proba(model, features.iloc[test]), cutoff)
                reused[name] = {key: result[key] for key in ("pr_auc_ap", "f1", "recall")}
            rows.append(dict(seed=seed, role=role, **reused[name]))
    return rows


def run_source(source, frame, external, options, info, prefix):
    print(f"Preparing {source}", flush=True)
    features = feature_frame(frame.url)
    labels = frame.label.to_numpy()
    groups = frame.group.to_numpy()
    train, validation, test = split(frame, SEED)
    configs = [(name, name, None) for name in models(SEED)]
    configs.extend((family, family, None) for family in FAMILIES if family != BASELINE)
    studies, search, history = {}, [], []
    for family in FAMILIES:
        study = tune(family, features.iloc[train], labels[train], groups[train], options.out,
                     f"{prefix}_{source}_{family}", SEED, options.threads, options.trials, options.timeout)
        name = f"{family}_tuned"
        studies[name] = study
        configs.append((name, family, study.best_params))
        search.append(dict(experiment=source, model=name, trials=len(study.trials),
                           complete=sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials),
                           cv_ap=study.best_value, **study.best_params))
        history.extend(dict(experiment=source, model=name, trial=t.number, state=t.state.name, ap=t.value)
                       for t in study.trials)

    if external is not None:
        ext = other_source(frame, external)
        external_features = feature_frame(ext.url)
    records, cross, predictions, metrics, curve = [], [], {}, {}, []
    model_dir = options.out / "models" / source
    model_dir.mkdir(parents=True, exist_ok=True)
    for config in configs:
        name, _, params = config
        model = get_model(config, labels[train], SEED, options.threads)
        start = perf_counter()
        model.fit(features.iloc[train], labels[train])
        train_seconds = perf_counter() - start
        validation_scores = proba(model, features.iloc[validation])
        cutoff = threshold(labels[validation], validation_scores)
        validation_ap = average_precision_score(labels[validation], validation_scores)
        test_scores = proba(model, features.iloc[test])
        result = evaluate(labels[test], test_scores, cutoff)
        metrics[name] = {key: result[key] for key in ("pr_auc_ap", "f1", "recall")}
        predictions[name] = (test_scores, cutoff)
        path = model_dir / f"{name}.joblib"
        joblib.dump(bundle(model, config, features.columns, cutoff, source, info), path, compress=3)
        latency_ms = url_latency_ms(model, options.latency_repeats)
        records.append(dict(experiment=source, model=name, validation_ap=validation_ap,
                            train_seconds=train_seconds, model_bytes=path.stat().st_size,
                            latency_ms=latency_ms, **result))
        if source == "pooled":
            precision, recall, _ = precision_recall_curve(labels[test], test_scores)
            curve.extend(dict(model=name, precision=p, recall=r) for p, r in zip(precision, recall))
        if external is not None and params is not None:
            cross.append(evaluate(ext.label.to_numpy(), proba(model, external_features), cutoff,
                                  experiment=source, model=name))
        print(f"{source} {name}: validation AP={validation_ap:.5f}", flush=True)

    winner = max(records, key=lambda record: record["validation_ap"])["model"]
    roles = {"winner": winner, "baseline": BASELINE}
    confidence = paired_bootstrap(groups[test], labels[test],
                                  {role: predictions[name] for role, name in roles.items()}, options.bootstrap)
    for row in confidence:
        role = row["role"]
        metric = "pr_auc_ap" if row["metric"] == "ap" else row["metric"]
        point = (metrics[winner][metric] - metrics[BASELINE][metric] if role == "winner_minus_baseline"
                 else metrics[roles[role]][metric])
        row.update(experiment=source, estimate=point)
    by_name = {config[0]: config for config in configs}
    stable = stability(frame, features, labels, {role: by_name[name] for role, name in roles.items()},
                       {role: metrics[name] for role, name in roles.items()}, options.threads)
    for row in stable:
        row["experiment"] = source
    importance = []
    tuned_reference = winner if winner in studies else max(
        (record for record in records if record["model"] in studies),
        key=lambda record: record["validation_ap"],
    )["model"]
    study = studies[tuned_reference]
    if sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) >= 2:
        evaluator = optuna.importance.FanovaImportanceEvaluator(seed=SEED)
        role = "winner" if tuned_reference == winner else "best_tuned"
        importance = [dict(experiment=source, model=tuned_reference, role=role, parameter=k, importance=v)
                      for k, v in optuna.importance.get_param_importances(study, evaluator=evaluator).items()]
    return winner, dict(metrics=records, external=cross, bootstrap=confidence, stability=stable,
                        best_params=search, optuna_history=history, importance=importance, pr_curve=curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/part1"))
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--timeout", type=int, default=1800, help="Seconds per Optuna study")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--latency-repeats", type=int, default=1000)
    options = parser.parse_args()
    if min(options.trials, options.timeout, options.threads, options.bootstrap, options.latency_repeats) < 1:
        parser.error("All budgets must be positive")
    options.out.mkdir(parents=True, exist_ok=True)
    info = versions()
    data, hashes = datasets()
    prefix = study_prefix(hashes, info, options.threads, options.trials)
    write_json(options.out / "run_info.json", dict(seed=SEED, versions=info, dataset_hashes=hashes,
                                                  trials=options.trials, timeout=options.timeout,
                                                  threads=options.threads, bootstrap=options.bootstrap,
                                                  latency_repeats=options.latency_repeats))
    selected = {}
    outputs = {}
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with threadpool_limits(limits=options.threads):
        for source, (frame, external) in data.items():
            selected[source], records = run_source(source, frame, external, options, info, prefix)
            for key, rows in records.items():
                outputs.setdefault(key, []).extend(rows)
                pd.DataFrame(outputs[key]).to_csv(options.out / f"{key}.csv", index=False)
            write_json(options.out / "selected.json", selected)
    stable = pd.DataFrame(outputs["stability"])
    stable.groupby(["experiment", "role"])[["pr_auc_ap", "f1", "recall"]].agg(["mean", "std"]).to_csv(
        options.out / "stability_summary.csv")
    from scripts.research_charts import part1_charts
    part1_charts(options.out)
    winner = selected["pooled"]
    if winner != BASELINE and options.out == Path("artifacts/part1"):
        baseline = Path("artifacts/model_pooled_hgb_baseline.joblib")
        current = Path("artifacts/model_pooled.joblib")
        if not baseline.exists():
            baseline_source = options.out / "models" / "pooled" / f"{BASELINE}.joblib"
            if current.is_file() and joblib.load(current)["model_name"] == BASELINE:
                baseline_source = current
            shutil.copyfile(baseline_source, baseline)
        shutil.copyfile(options.out / "models" / "pooled" / f"{winner}.joblib", options.out / "model_pooled.joblib")
        temporary = Path("artifacts/model_pooled.joblib.part")
        shutil.copyfile(options.out / "model_pooled.joblib", temporary)
        temporary.replace(current)


if __name__ == "__main__":
    main()

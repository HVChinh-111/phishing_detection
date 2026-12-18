"""Calibrate Part 1 winners and compare class-conditional prediction sets."""
import argparse
import json
from pathlib import Path
import shutil

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from phishing_detector.calibration import calibrated_scores, ece, fit_calibrator, METHODS, reliability, validation_halves
from phishing_detector.conformal import ALPHAS, assess_sets, fit_quantiles, prediction_sets
from phishing_detector.experiments import BASELINE, SEED, datasets, other_source, versions, write_json
from phishing_detector.features import feature_frame
from phishing_detector.training import evaluate, proba, split, threshold

RISK_ALPHAS = tuple(sorted(set(ALPHAS) | set(np.linspace(.01, .98, 40))))
DEPLOYMENT_METHOD = "platt"


def policy(labels, predicted, decided):
    actual, prediction = labels[decided], predicted[decided]
    tn, fp, fn, tp = np.bincount(2 * actual + prediction, minlength=4)
    accuracy = (tn + tp) / len(actual) if len(actual) else np.nan
    return dict(decided=int(decided.sum()), coverage=float(decided.mean()), accuracy=accuracy,
                precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                fp=fp, fn=fn, tn=tn, tp=tp, risk=1 - accuracy)


def policies(labels, scores, validation_labels, validation_scores, cutoff, meta, results):
    validation_margin = np.abs(validation_scores - cutoff)
    test_margin = np.abs(scores - cutoff)
    binary = scores >= cutoff
    full = policy(labels, binary, np.ones(len(labels), dtype=bool))
    for alpha in RISK_ALPHAS:
        quantiles = fit_quantiles(validation_scores, validation_labels, alpha)
        included = prediction_sets(scores, quantiles)
        decided = included.sum(axis=1) == 1
        stats = policy(labels, included[:, 1], decided)
        calibration_sets = prediction_sets(validation_scores, quantiles)
        validation_deferral = (calibration_sets.sum(axis=1) != 1).mean()
        margin = np.quantile(validation_margin, validation_deferral, method="higher") if validation_deferral else 0
        band = policy(labels, binary, test_margin >= margin)
        for name, measures in [("mondrian", stats), ("threshold_band", band), ("f2", full)]:
            results["risk_coverage"].append(dict(meta, alpha=alpha, policy=name, **measures))
        if alpha in ALPHAS:
            results["conformal"].append(dict(
                meta, alpha=alpha, threshold=cutoff, q0=quantiles[0], q1=quantiles[1],
                **assess_sets(labels, included), **stats,
                **{f"f2_{key}": value for key, value in full.items()},
                **{f"band_{key}": value for key, value in band.items()},
            ))


def add_calibration(labels, scores, cutoff, meta, results):
    results["calibration"].append(dict(
        evaluate(labels, scores, cutoff, **meta), log_loss=log_loss(labels, scores, labels=[0, 1]),
        ece=ece(labels, scores), ece_equal_count=ece(labels, scores, equal_count=True),
    ))
    results["reliability"].extend(dict(meta, **row) for row in reliability(labels, scores))


def run_source(source, frame, external, part1, winner, out, results):
    train, validation, test = split(frame, SEED)
    groups = frame.group.to_numpy()
    labels = frame.label.to_numpy()
    half1, half2 = validation_halves(labels[validation], groups[validation], SEED)
    v1, v2 = validation[half1], validation[half2]
    group_sets = [set(groups[index]) for index in (train, v1, v2, test)]
    assert all(a.isdisjoint(b) for i, a in enumerate(group_sets) for b in group_sets[i + 1:])
    split_info = dict(seed=SEED, v1_rows=len(v1), v2_rows=len(v2),
                      v1_domains=len(group_sets[1]), v2_domains=len(group_sets[2]))
    results["validation_splits"].append(dict(experiment=source, **split_info))

    validation_features = feature_frame(frame.url.iloc[validation])
    test_features = feature_frame(frame.url.iloc[test])
    ext = other_source(frame, external) if external is not None else None
    external_features = feature_frame(ext.url) if ext is not None else None
    model_roles = [(winner, "winner")]
    if winner != BASELINE:
        model_roles.append((BASELINE, "baseline"))
    for name, role in model_roles:
        print(f"{source} {role}: {name}", flush=True)
        bundle = joblib.load(part1 / "models" / source / f"{name}.joblib")
        model, columns = bundle["model"], bundle["features"]
        validation_scores = proba(model, validation_features[columns])
        test_scores = proba(model, test_features[columns])
        sets = [("test", labels[test], test_scores)]
        if ext is not None:
            sets.append(("external", ext.label.to_numpy(), proba(model, external_features[columns])))
        if source == "pooled":
            sources = frame.source.to_numpy()[test]
            for origin in np.unique(sources):
                mask = sources == origin
                sets.append((f"test:{origin}", labels[test][mask], test_scores[mask]))

        for method in METHODS:
            calibrator = fit_calibrator(method, validation_scores[half1], labels[v1])
            v2_scores = calibrated_scores(calibrator, validation_scores[half2])
            cutoff = threshold(labels[v2], v2_scores)
            for target, actual, raw_scores in sets:
                scores = calibrated_scores(calibrator, raw_scores)
                meta = dict(experiment=source, model=name, role=role, split=target, calibration=method,
                            reference_threshold=bundle["threshold"])
                add_calibration(actual, scores, cutoff, meta, results)
                policies(actual, scores, labels[v2], v2_scores, cutoff, meta, results)

            if method == DEPLOYMENT_METHOD and role == "winner":
                conformal = {alpha: fit_quantiles(v2_scores, labels[v2], alpha) for alpha in ALPHAS}
                path = out / f"model_{source}.joblib"
                joblib.dump(dict(bundle, threshold=cutoff, calibrator=calibrator, conformal=conformal,
                                 calibration_split_info=split_info, default_alpha=.05), path, compress=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part1", type=Path, default=Path("artifacts/part1"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/part4"))
    parser.add_argument("--no-publish", action="store_true", help="Keep calibrated bundles in the output folder only")
    options = parser.parse_args()
    selected = json.loads((options.part1 / "selected.json").read_text(encoding="utf-8"))
    info = json.loads((options.part1 / "run_info.json").read_text(encoding="utf-8"))
    data, hashes = datasets()
    if set(selected) != set(data):
        raise ValueError("Part 1 must complete all three experiments before Part 4.")
    if info["dataset_hashes"] != hashes or info["versions"] != versions():
        raise ValueError("Part 1 data or environment differs. Re-run Part 1 in this environment.")
    options.out.mkdir(parents=True, exist_ok=True)
    results = {key: [] for key in ("calibration", "reliability", "conformal", "risk_coverage", "validation_splits")}
    with threadpool_limits(info["threads"]):
        for source, (frame, external) in data.items():
            run_source(source, frame, external, options.part1, selected[source], options.out, results)
            for key, rows in results.items():
                pd.DataFrame(rows).to_csv(options.out / f"{key}.csv", index=False)
    write_json(options.out / "run_info.json", dict(info, deployment_method=DEPLOYMENT_METHOD,
                                                  alphas=ALPHAS, selected=selected))

    from scripts.research_charts import part4_charts
    part4_charts(options.out)
    from predict import predict

    examples = []
    for display in ("hxxps://www[.]google[.]com/", "hxxps://telegramus[.]com[.]cn/"):
        url = display.replace("hxxps://", "https://").replace("[.]", ".")
        result = predict(url, options.out / "model_pooled.joblib")
        examples.append(dict(url=display, score=result["phishing_score"], threshold=result["threshold"],
                             prediction=result["prediction"], conformal_status=result["conformal_status"]))
    pd.DataFrame(examples).to_csv(options.out / "demo_predictions.csv", index=False)
    if not options.no_publish and options.out == Path("artifacts/part4"):
        for source in data:
            name = f"model_{source}.joblib"
            current = Path("artifacts") / name
            backup = current.with_name(f"{current.stem}_precalibration.joblib")
            if current.exists() and not backup.exists():
                shutil.copyfile(current, backup)
            temporary = current.with_suffix(".joblib.part")
            shutil.copyfile(options.out / name, temporary)
            temporary.replace(current)


if __name__ == "__main__":
    main()

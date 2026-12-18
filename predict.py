"""Predict one URL locally without fetching or resolving it."""
import argparse
import json
from pathlib import Path

import joblib

from phishing_detector.calibration import calibrated_scores
from phishing_detector.conformal import ALPHAS, prediction_sets
from phishing_detector.features import PSL_BACKEND, feature_frame
from phishing_detector.training import proba


def score_bundle(bundle, features, alpha=None):
    if bundle.get("psl_backend") != PSL_BACKEND:
        raise RuntimeError("PSL backend differs from training. Run python train.py on this machine.")
    raw = proba(bundle["model"], features[bundle["features"]])
    p = float(calibrated_scores(bundle.get("calibrator"), raw)[0])
    cutoff = bundle["threshold"]
    label = int(p >= cutoff)
    result = dict(label=label, prediction="Phishing" if label else "Legitimate", phishing_score=p,
                  threshold=cutoff, model=bundle["model_name"],
                  note="Model score, not proof of safety; no network request made.")
    if bundle.get("conformal"):
        alpha = bundle.get("default_alpha", .05) if alpha is None else alpha
        if alpha not in bundle["conformal"]:
            raise ValueError(f"Unsupported conformal alpha: {alpha}")
        included = prediction_sets([p], bundle["conformal"][alpha])[0]
        prediction_set = [name for name, match in zip(("Legitimate", "Phishing"), included) if match]
        result.update(raw_score=float(raw[0]), calibration=bundle["calibrator"]["method"],
                      conformal_alpha=alpha, conformal_set=prediction_set,
                      conformal_status=prediction_set[0] if len(prediction_set) == 1 else "Uncertain",
                      note="Calibrated on historical data. Conformal coverage assumes exchangeability; no network request made.")
        if len(prediction_set) != 1:
            result["conformal_message"] = "Chưa chắc chắn, cần kiểm tra thêm"
    return result


def predict(url, model_path, alpha=None):
    return score_bundle(joblib.load(model_path), feature_frame([url]), alpha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--model", default=Path(__file__).resolve().parent / "artifacts/model_pooled.joblib")
    parser.add_argument("--alpha", type=float, choices=ALPHAS, default=None)
    arguments = parser.parse_args()
    print(json.dumps(predict(arguments.url, arguments.model, arguments.alpha), indent=2))

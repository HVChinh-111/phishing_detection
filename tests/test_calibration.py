import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from phishing_detector.calibration import calibrated_scores, ece, fit_calibrator, METHODS, validation_halves
from phishing_detector.features import feature_frame, PSL_BACKEND
from phishing_detector.training import split
from predict import predict


class CalibrationTests(unittest.TestCase):
    def test_disjoint_domain_splits(self):
        frame = pd.DataFrame({"group": np.repeat(np.arange(100), 2), "label": np.tile([0, 1], 100)})
        train, validation, test = split(frame, 42)
        labels, groups = frame.label.to_numpy(), frame.group.to_numpy()
        v1, v2 = validation_halves(labels[validation], groups[validation], 42)
        partitions = [set(groups[index]) for index in (train, validation[v1], validation[v2], test)]
        self.assertTrue(all(a.isdisjoint(b) for i, a in enumerate(partitions) for b in partitions[i + 1:]))

    def test_ece(self):
        self.assertEqual(ece([0, 1], [0., 1.]), 0.)
        for equal_count in (False, True):
            self.assertAlmostEqual(ece([0, 0, 1, 1], [.2, .2, .8, .8], 2, equal_count), .2)

    def test_calibrators_monotone_and_bounded(self):
        scores = np.linspace(0, 1, 20)
        labels = scores > .5
        for method in METHODS:
            with self.subTest(method=method):
                transformed = calibrated_scores(fit_calibrator(method, scores, labels), scores)
                self.assertTrue(np.all((0 <= transformed) & (transformed <= 1)))
                self.assertTrue(np.all(np.diff(transformed) >= 0))

    def test_old_and_new_bundle(self):
        features = feature_frame(["https://example.org/", "https://example.net/"])
        model = DummyClassifier().fit(features, [0, 1])
        old = dict(model=model, features=list(features.columns), model_name="Dummy", threshold=.6,
                   psl_backend=PSL_BACKEND)
        new = dict(old, calibrator={"method": "raw"}, conformal={.05: {0: .8, 1: .8}})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "model.joblib")
            joblib.dump(old, path)
            self.assertNotIn("conformal_status", predict("https://example.org/", path))
            joblib.dump(new, path)
            result = predict("https://example.org/", path)
            self.assertEqual(result["prediction"], "Legitimate")
            self.assertEqual(result["conformal_status"], "Uncertain")

import unittest

import numpy as np
import pandas as pd

from phishing_detector.boosting_models import FAMILIES, make_model, positive_weight


class BoostingTests(unittest.TestCase):
    def test_models_fit_and_score_positive_class(self):
        labels = np.tile([0, 0, 0, 1], 20)
        features = pd.DataFrame({"x": labels + np.linspace(0, .2, len(labels))})
        iterations = dict(HistGradientBoosting={"max_iter": 4}, CatBoost={"iterations": 4},
                          XGBoost={"n_estimators": 4}, LightGBM={"n_estimators": 4})
        for name in FAMILIES:
            with self.subTest(model=name):
                model = make_model(name, labels, 42, 1, iterations[name])
                model.fit(features, labels)
                scores = model.predict_proba(features)
                self.assertIn(1, model.classes_)
                self.assertTrue(np.all((0 <= scores) & (scores <= 1)))
                np.testing.assert_allclose(scores.sum(axis=1), 1)

    def test_fold_class_weights(self):
        labels = np.array([0, 0, 0, 0, 1, 1])
        self.assertEqual(positive_weight(labels), 2)
        self.assertEqual(make_model("XGBoost", labels, 42, 1).get_params()["scale_pos_weight"], 2)
        self.assertEqual(make_model("LightGBM", labels, 42, 1).get_params()["class_weight"], "balanced")
        self.assertEqual(make_model("CatBoost", labels, 42, 1).get_params()["auto_class_weights"], "Balanced")

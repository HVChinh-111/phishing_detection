import unittest

import numpy as np

from phishing_detector.conformal import ALPHAS, assess_sets, fit_quantiles, prediction_sets


class ConformalTests(unittest.TestCase):
    def test_exchangeable_class_coverage(self):
        rng = np.random.default_rng(42)
        calibration = rng.random(16000)
        test = rng.random(40000)
        labels = np.arange(len(calibration)) % 2
        test_labels = np.arange(len(test)) % 2
        for alpha in ALPHAS:
            quantiles = fit_quantiles(calibration, labels, alpha)
            result = assess_sets(test_labels, prediction_sets(test, quantiles))
            for name in ("coverage_0", "coverage_1"):
                self.assertAlmostEqual(result[name], 1 - alpha, delta=.013)

    def test_empty_sets_count_as_uncertain(self):
        scores = np.array([.05, .55, .95])
        outcomes = prediction_sets(scores, {0: .2, 1: .2})
        result = assess_sets([0, 0, 1], outcomes)
        self.assertEqual(result["empty"], 1)
        self.assertAlmostEqual(result["uncertain"], 1 / 3)

    def test_small_class_conservative_bound(self):
        self.assertEqual(fit_quantiles([.2, .8], [0, 1], .01), {0: 1.0, 1: 1.0})

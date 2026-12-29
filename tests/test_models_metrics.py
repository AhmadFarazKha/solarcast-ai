import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solarcast import metrics
from solarcast.data import generate_series
from solarcast.models import (FEATURE_NAMES, EnsembleForecaster,
                              GradientBoostingStumps, RidgeRegression,
                              build_features)


class TestMetrics(unittest.TestCase):
    def test_mae_rmse_known_values(self):
        self.assertAlmostEqual(metrics.mae([1, 2, 3], [1, 2, 5]), 2 / 3)
        self.assertAlmostEqual(metrics.rmse([1, 2, 3], [1, 2, 5]),
                               (4 / 3) ** 0.5)

    def test_mape_excludes_tiny_actuals(self):
        # 0.01 kW hour excluded; only the 2 kW hour counts -> 10%.
        self.assertAlmostEqual(metrics.mape([0.01, 2.0], [5.0, 1.8]), 10.0)

    def test_r2_perfect_and_mean(self):
        self.assertAlmostEqual(metrics.r2([1, 2, 3], [1, 2, 3]), 1.0)
        self.assertAlmostEqual(metrics.r2([1, 2, 3], [2, 2, 2]), 0.0)

    def test_skill_score(self):
        self.assertAlmostEqual(metrics.skill_score(0.05, 0.10), 0.5)
        self.assertAlmostEqual(metrics.skill_score(0.10, 0.10), 0.0)

    def test_interval_coverage(self):
        self.assertAlmostEqual(
            metrics.interval_coverage([1, 5, 3], [0, 0, 0], [2, 4, 4]), 2 / 3)

    def test_quantile(self):
        self.assertAlmostEqual(metrics.quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(metrics.quantile([1, 2, 3, 4], 0.0), 1.0)
        self.assertAlmostEqual(metrics.quantile([1, 2, 3, 4], 1.0), 4.0)
        with self.assertRaises(ValueError):
            metrics.quantile([], 0.5)


class TestModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        records = generate_series(days=365, seed=42)
        cls.X, cls.y, cls.kept = build_features(records)
        split = int(len(cls.X) * 0.8)
        cls.X_tr, cls.y_tr = cls.X[:split], cls.y[:split]
        cls.X_te, cls.y_te = cls.X[split:], cls.y[split:]

    def test_feature_shape_and_names(self):
        self.assertEqual(len(self.X[0]), len(FEATURE_NAMES))
        self.assertEqual(len(self.X), 365 * 24 - 24)

    def test_lag24_is_yesterday_same_hour(self):
        records = generate_series(days=10, seed=3)
        X, y, kept = build_features(records)
        self.assertEqual(X[0][10], records[0]["power_kw"])
        self.assertEqual(kept[0]["hour"], records[24]["hour"])

    def test_ridge_learns_and_beats_mean(self):
        model = RidgeRegression(alpha=1.0).fit(self.X_tr, self.y_tr)
        preds = model.predict(self.X_te)
        mean_pred = [sum(self.y_tr) / len(self.y_tr)] * len(self.y_te)
        self.assertLess(metrics.rmse(self.y_te, preds),
                        metrics.rmse(self.y_te, mean_pred) * 0.3)
        self.assertGreater(model.coefficients()["clear_sky_kw"], 0)
        self.assertLess(model.coefficients()["clear_x_cloud"], 0)

    def test_boosting_learns_and_importances_sum_to_one(self):
        model = GradientBoostingStumps(n_estimators=60).fit(self.X_tr, self.y_tr)
        preds = model.predict(self.X_te)
        self.assertLess(metrics.rmse(self.y_te, preds), 0.15)
        self.assertAlmostEqual(sum(model.importances_.values()), 1.0, places=6)
        top = max(model.importances_, key=model.importances_.get)
        self.assertIn(top, ("clear_sky_kw", "clear_sky_kw_sq"))

    def test_ensemble_clipped_to_capacity(self):
        model = EnsembleForecaster(capacity_kw=5.0).fit(
            self.X_tr[:2000], self.y_tr[:2000])
        extreme = [100.0] * len(FEATURE_NAMES)
        self.assertLessEqual(model.predict_one(extreme), 5.0)
        self.assertGreaterEqual(model.predict_one([-100.0] * len(FEATURE_NAMES)), 0.0)


if __name__ == "__main__":
    unittest.main()

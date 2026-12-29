import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solarcast.advice import (best_heavy_load_window, build_advice,
                              simulate_battery)
from solarcast.forecast import run_pipeline


class TestAdvice(unittest.TestCase):
    def setUp(self):
        # Bell-shaped synthetic forecast peaking at noon.
        self.forecast = [0.0] * 6 + [0.4, 1.0, 1.8, 2.6, 3.2, 3.6,
                                     3.8, 3.6, 3.1, 2.4, 1.5, 0.7] + [0.0] * 6

    def test_heavy_load_window_covers_midday(self):
        window = best_heavy_load_window(self.forecast)
        self.assertTrue(10 <= window["start_hour"] <= 12)
        self.assertEqual(window["end_hour"] - window["start_hour"], 3)
        self.assertGreater(window["avg_kw"], 3.0)

    def test_battery_soc_bounds_and_energy_balance(self):
        result = simulate_battery(self.forecast, battery_kwh=10.0)
        self.assertEqual(len(result["soc_pct_by_hour"]), 24)
        self.assertTrue(all(0.0 <= v <= 100.0
                            for v in result["soc_pct_by_hour"]))
        self.assertGreaterEqual(result["grid_import_kwh"], 0.0)
        self.assertGreaterEqual(result["grid_export_kwh"], 0.0)

    def test_battery_full_on_strong_day(self):
        strong = [0.0] * 6 + [2.0, 3.5, 4.5, 5.0, 5.0, 5.0,
                              5.0, 5.0, 4.5, 3.5, 2.0, 1.0] + [0.0] * 6
        result = simulate_battery(strong, battery_kwh=5.0, start_soc_pct=80)
        self.assertIsNotNone(result["battery_full_at"])
        self.assertGreater(result["grid_export_kwh"], 0.0)

    def test_zero_forecast_imports_everything(self):
        result = simulate_battery([0.0] * 24, battery_kwh=10.0,
                                  start_soc_pct=0)
        self.assertEqual(result["solar_self_consumed_kwh"], 0.0)
        self.assertGreater(result["grid_import_kwh"], 10.0)

    def test_build_advice_shape(self):
        advice = build_advice(self.forecast)
        self.assertAlmostEqual(advice["total_forecast_kwh"],
                               sum(self.forecast), places=1)
        self.assertEqual(advice["peak_hour"], 12)
        self.assertGreaterEqual(len(advice["tips"]), 4)


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Shorter run keeps the suite fast while exercising every stage.
        cls.out = run_pipeline(days=365, seed=42)
        cls.results = cls.out["results"]

    def test_synthetic_labelling(self):
        self.assertTrue(self.results["synthetic_data"])

    def test_time_split_sizes(self):
        s = self.results["split"]
        total = s["train_hours"] + s["calibration_hours"] + s["test_hours"]
        self.assertEqual(total, 365 * 24 - 24)
        self.assertLess(s["test_start_date"], s["test_end_date"])

    def test_ensemble_beats_both_baselines(self):
        self.assertGreater(self.results["skill_vs_persistence"], 0.3)
        self.assertGreater(self.results["skill_vs_clear_sky"], 0.3)
        self.assertLess(self.results["ensemble"]["rmse_kw"],
                        self.results["persistence_baseline"]["rmse_kw"])

    def test_band_coverage_near_nominal_daytime(self):
        coverage = self.results["band_80pct_coverage_daytime"]
        self.assertTrue(0.60 <= coverage <= 0.97,
                        f"daytime coverage {coverage} far from 0.80")

    def test_tomorrow_forecast_shape_and_night_zero(self):
        tomorrow = self.out["tomorrow"]
        self.assertEqual(len(tomorrow), 24)
        for row in tomorrow:
            self.assertLessEqual(row["lower_kw"], row["forecast_kw"] + 1e-9)
            self.assertLessEqual(row["forecast_kw"], row["upper_kw"] + 1e-9)
            if row["clear_sky_kw"] == 0:
                self.assertEqual(row["forecast_kw"], 0.0)
        self.assertGreater(sum(r["forecast_kw"] for r in tomorrow), 5.0)

    def test_blend_weight_constrained(self):
        self.assertTrue(0.5 <= self.results["ensemble_ridge_weight"] <= 0.95)


if __name__ == "__main__":
    unittest.main()

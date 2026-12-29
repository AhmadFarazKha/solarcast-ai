import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solarcast import geometry
from solarcast.data import daily_energy_kwh, generate_series


class TestGeometry(unittest.TestCase):
    def test_declination_solstices(self):
        self.assertGreater(geometry.declination_deg(172), 23.0)   # ~21 Jun
        self.assertLess(geometry.declination_deg(355), -23.0)     # ~21 Dec

    def test_declination_rejects_bad_day(self):
        with self.assertRaises(ValueError):
            geometry.declination_deg(0)
        with self.assertRaises(ValueError):
            geometry.declination_deg(400)

    def test_hour_angle_noon_zero(self):
        self.assertEqual(geometry.hour_angle_deg(12), 0.0)
        self.assertEqual(geometry.hour_angle_deg(9), -45.0)
        self.assertEqual(geometry.hour_angle_deg(15), 45.0)

    def test_sun_down_at_midnight_islamabad(self):
        self.assertLessEqual(geometry.cos_zenith(33.72, 172, 0), 0)
        self.assertEqual(geometry.clear_sky_ghi_wm2(33.72, 172, 0), 0.0)

    def test_noon_ghi_summer_beats_winter(self):
        summer = geometry.clear_sky_ghi_wm2(33.72, 172, 12)
        winter = geometry.clear_sky_ghi_wm2(33.72, 355, 12)
        self.assertGreater(summer, winter)
        self.assertGreater(summer, 700)
        self.assertLess(winter, 650)

    def test_clear_sky_power_bounds_and_heat_derate(self):
        cool = geometry.clear_sky_power_kw(33.72, 172, 12, 5.0, temp_c=20)
        hot = geometry.clear_sky_power_kw(33.72, 172, 12, 5.0, temp_c=45)
        self.assertGreater(cool, hot)
        self.assertLessEqual(cool, 5.0)
        self.assertEqual(geometry.clear_sky_power_kw(33.72, 172, 2, 5.0), 0.0)

    def test_daylight_longer_in_summer(self):
        self.assertGreater(geometry.daylight_hours(33.72, 172),
                           geometry.daylight_hours(33.72, 355))

    def test_air_mass_increases_toward_horizon(self):
        self.assertLess(geometry.air_mass(1.0), geometry.air_mass(0.3))
        self.assertEqual(geometry.air_mass(0.0), float("inf"))


class TestSyntheticData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = generate_series(days=120, seed=7)

    def test_record_count_and_labelling(self):
        self.assertEqual(len(self.records), 120 * 24)
        self.assertTrue(all(r["synthetic"] for r in self.records))

    def test_deterministic_seed(self):
        again = generate_series(days=120, seed=7)
        self.assertEqual(self.records[500]["power_kw"],
                         again[500]["power_kw"])

    def test_different_seed_differs(self):
        other = generate_series(days=120, seed=8)
        self.assertNotEqual([r["power_kw"] for r in self.records[:200]],
                            [r["power_kw"] for r in other[:200]])

    def test_power_within_capacity_and_zero_at_night(self):
        for r in self.records:
            self.assertGreaterEqual(r["power_kw"], 0.0)
            self.assertLessEqual(r["power_kw"], 5.0)
            if r["clear_sky_kw"] == 0:
                self.assertEqual(r["power_kw"], 0.0)

    def test_cloud_and_forecast_in_unit_interval(self):
        for r in self.records:
            self.assertTrue(0.0 <= r["cloud_cover"] <= 1.0)
            self.assertTrue(0.0 <= r["cloud_forecast"] <= 1.0)

    def test_daily_energy_positive_in_spring(self):
        totals = daily_energy_kwh(self.records)
        self.assertEqual(len(totals), 120)
        self.assertTrue(all(v > 3.0 for v in totals.values()))


if __name__ == "__main__":
    unittest.main()

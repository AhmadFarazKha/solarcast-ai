"""Seeded SYNTHETIC hourly rooftop-solar data for a Pakistan rooftop.

Everything produced here is synthetic and labelled as such: it imitates the
shape of real generation (clear-sky bell curve, monsoon-season cloudiness,
heat derate, dust) so the forecasting pipeline can be developed and measured
honestly before a real inverter/weather feed is connected. No real household
or plant data is used anywhere in this project.
"""
import math
import random
from datetime import date, timedelta

from .geometry import clear_sky_power_kw

DEFAULT_LAT = 33.72          # Islamabad (approx.)
DEFAULT_CAPACITY_KW = 5.0    # typical 5 kW rooftop system


def _seasonal_cloud_base(day_of_year):
    """Mean cloud cover: dry winters, cloudy monsoon (Jul-Aug) peak."""
    monsoon = 0.38 * math.exp(-((day_of_year - 215) / 38.0) ** 2)
    winter = 0.10 * math.exp(-((day_of_year - 20) / 30.0) ** 2)
    return 0.16 + monsoon + winter


def _seasonal_temp(day_of_year, hour, cloud):
    """Ambient temperature (degC): hot summers, cool winters, diurnal swing."""
    annual = 24.0 + 11.0 * math.sin(math.radians(360.0 * (day_of_year - 105) / 365.0))
    diurnal = 5.5 * math.sin(math.radians(15.0 * (hour - 9.0)))
    return annual + diurnal - 3.0 * cloud


def generate_series(days=730, seed=42, lat_deg=DEFAULT_LAT,
                    capacity_kw=DEFAULT_CAPACITY_KW, start=date(2025, 3, 1)):
    """Return a list of hourly synthetic records (dicts), chronological.

    Each record carries the *actual* (synthetic) weather and generation plus
    a noisy *forecast* of cloud cover / temperature, which is what a real
    day-ahead forecaster would have access to.
    """
    rng = random.Random(seed)
    records = []
    cloud_state = 0.2
    for d in range(days):
        current = start + timedelta(days=d)
        doy = current.timetuple().tm_yday
        daily_cloud_bias = rng.gauss(0.0, 0.16)
        dust = max(0.0, min(1.0, 0.25 + 0.35 * math.sin(
            math.radians(360.0 * (doy - 120) / 365.0)) + rng.gauss(0, 0.08)))
        for hour in range(24):
            base = _seasonal_cloud_base(doy) + daily_cloud_bias
            # AR(1) hourly cloud evolution around the daily/seasonal base.
            cloud_state = 0.72 * cloud_state + 0.28 * base + rng.gauss(0, 0.09)
            cloud = max(0.0, min(1.0, cloud_state))
            temp = _seasonal_temp(doy, hour, cloud) + rng.gauss(0, 0.8)
            humidity = max(5.0, min(98.0, 45.0 + 40.0 * cloud
                                    - 0.7 * (temp - 24.0) + rng.gauss(0, 4)))
            clear_kw = clear_sky_power_kw(lat_deg, doy, hour, capacity_kw, temp)
            attenuation = (1.0 - 0.78 * cloud ** 1.25) * (1.0 - 0.13 * dust)
            noise = rng.gauss(0, 0.025) * clear_kw
            power = max(0.0, min(capacity_kw, clear_kw * attenuation + noise))
            if clear_kw <= 0:
                power = 0.0
            records.append({
                "date": current.isoformat(),
                "day_index": d,
                "day_of_year": doy,
                "hour": hour,
                "clear_sky_kw": round(clear_kw, 4),
                "cloud_cover": round(cloud, 4),
                "cloud_forecast": round(max(0.0, min(1.0, cloud + rng.gauss(0, 0.11))), 4),
                "temp_c": round(temp, 2),
                "temp_forecast_c": round(temp + rng.gauss(0, 1.2), 2),
                "humidity_pct": round(humidity, 1),
                "dust_index": round(dust, 4),
                "power_kw": round(power, 4),
                "synthetic": True,
            })
    return records


def daily_energy_kwh(records):
    """Aggregate hourly kW records into {date: kWh} (1 h steps)."""
    totals = {}
    for r in records:
        totals[r["date"]] = totals.get(r["date"], 0.0) + r["power_kw"]
    return totals

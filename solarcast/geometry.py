"""Clear-sky solar geometry, implemented from first principles (stdlib only).

Simplified, documented approximations -- not a substitute for a validated
irradiance model such as Ineichen-Perez or REST2:
  * Solar declination: Cooper (1969) relation.
  * Hour angle: 15 degrees per hour from solar noon (local clock time is
    treated as solar time; longitude/equation-of-time correction omitted).
  * Clear-sky GHI: Meinel-style air-mass attenuation of the solar constant.
"""
import math

SOLAR_CONSTANT_WM2 = 1367.0


def declination_deg(day_of_year):
    """Cooper declination in degrees for day_of_year in 1..366."""
    if not 1 <= day_of_year <= 366:
        raise ValueError("day_of_year must be in 1..366")
    return 23.45 * math.sin(math.radians(360.0 * (284 + day_of_year) / 365.0))


def hour_angle_deg(hour):
    """Hour angle in degrees; negative in the morning, 0 at solar noon."""
    return 15.0 * (hour - 12.0)


def cos_zenith(lat_deg, day_of_year, hour):
    """Cosine of the solar zenith angle (<=0 means the sun is down)."""
    lat = math.radians(lat_deg)
    dec = math.radians(declination_deg(day_of_year))
    ha = math.radians(hour_angle_deg(hour))
    return (math.sin(lat) * math.sin(dec)
            + math.cos(lat) * math.cos(dec) * math.cos(ha))


def solar_elevation_deg(lat_deg, day_of_year, hour):
    cz = max(-1.0, min(1.0, cos_zenith(lat_deg, day_of_year, hour)))
    return 90.0 - math.degrees(math.acos(cz))


def air_mass(cos_z):
    """Kasten-Young relative optical air mass; inf at/below horizon."""
    if cos_z <= 0:
        return float("inf")
    zenith_deg = math.degrees(math.acos(min(1.0, cos_z)))
    return 1.0 / (cos_z + 0.50572 * (96.07995 - zenith_deg) ** -1.6364)


def clear_sky_ghi_wm2(lat_deg, day_of_year, hour):
    """Simplified clear-sky global horizontal irradiance in W/m^2."""
    cz = cos_zenith(lat_deg, day_of_year, hour)
    if cz <= 0:
        return 0.0
    am = air_mass(cz)
    # Meinel-style broadband transmittance through the atmosphere.
    transmittance = 0.72 ** (am ** 0.678)
    return SOLAR_CONSTANT_WM2 * cz * transmittance


def clear_sky_power_kw(lat_deg, day_of_year, hour, capacity_kw=5.0,
                       temp_c=25.0, system_efficiency=0.92):
    """Expected rooftop output (kW) under a clear sky.

    Includes a simple cell-temperature derate of -0.4%/degC above 25C cell
    temperature, where cell temperature is approximated as ambient plus
    irradiance-driven heating.
    """
    ghi = clear_sky_ghi_wm2(lat_deg, day_of_year, hour)
    if ghi <= 0:
        return 0.0
    cell_temp = temp_c + ghi / 40.0
    derate = 1.0 - 0.004 * max(0.0, cell_temp - 25.0)
    power = capacity_kw * (ghi / 1000.0) * system_efficiency * derate
    return max(0.0, min(capacity_kw, power))


def daylight_hours(lat_deg, day_of_year):
    """Approximate daylight duration in hours."""
    lat = math.radians(lat_deg)
    dec = math.radians(declination_deg(day_of_year))
    cos_ha = -math.tan(lat) * math.tan(dec)
    cos_ha = max(-1.0, min(1.0, cos_ha))
    return 2.0 * math.degrees(math.acos(cos_ha)) / 15.0

"""Turn an hourly forecast into household decisions (stdlib only).

Answers the questions a rooftop-solar home in Pakistan actually asks during
load-shedding season: when do I run the heavy loads, when will the battery
be full, and how much grid electricity will I still need tonight?
"""

# Typical synthetic household load profile (kW by hour): fridge/fans base,
# morning + evening peaks. Labelled synthetic like all data in this project.
HOUSEHOLD_LOAD_KW = [
    0.35, 0.32, 0.30, 0.30, 0.32, 0.45, 0.80, 1.10, 0.90, 0.70, 0.65, 0.75,
    1.20, 1.35, 1.10, 0.80, 0.75, 0.90, 1.40, 1.80, 1.90, 1.60, 1.10, 0.60,
]

HEAVY_LOADS = [
    ("washing machine", 0.5),
    ("water pump / motor", 1.1),
    ("iron", 1.0),
    ("1.5-ton AC (inverter, eco)", 1.2),
    ("electric geyser", 2.0),
]


def _fmt_hour(hour):
    suffix = "AM" if hour < 12 else "PM"
    shown = hour % 12 or 12
    return f"{shown}:00 {suffix}"


def best_heavy_load_window(forecast_kw, window_hours=3, earliest=8, latest=17):
    """Best consecutive window (max forecast energy) for heavy appliances."""
    best = None
    for start in range(earliest, latest - window_hours + 2):
        energy = sum(forecast_kw[start:start + window_hours])
        if best is None or energy > best[1]:
            best = (start, energy)
    start, energy = best
    return {
        "start_hour": start,
        "end_hour": start + window_hours,
        "label": f"{_fmt_hour(start)} - {_fmt_hour(start + window_hours)}",
        "forecast_energy_kwh": round(energy, 2),
        "avg_kw": round(energy / window_hours, 2),
    }


def simulate_battery(forecast_kw, load_kw=None, battery_kwh=10.0,
                     start_soc_pct=40.0, charge_efficiency=0.92,
                     discharge_efficiency=0.92, max_charge_kw=3.0):
    """Hourly battery simulation against the household load profile.

    Surplus solar charges the battery (then exports); deficits discharge it
    (then import from grid). Returns the SOC trace and energy totals.
    """
    load = load_kw or HOUSEHOLD_LOAD_KW
    soc = battery_kwh * start_soc_pct / 100.0
    soc_trace, grid_import, grid_export, solar_used = [], 0.0, 0.0, 0.0
    full_at = None
    for hour in range(24):
        solar, demand = forecast_kw[hour], load[hour]
        net = solar - demand
        if net >= 0:
            solar_used += demand
            charge = min(net, max_charge_kw,
                         (battery_kwh - soc) / charge_efficiency)
            charge = max(0.0, charge)
            soc += charge * charge_efficiency
            solar_used += charge
            grid_export += net - charge
        else:
            deficit = -net
            discharge = min(deficit / discharge_efficiency, soc)
            soc -= discharge
            delivered = discharge * discharge_efficiency
            solar_used += solar
            grid_import += deficit - delivered
        soc = max(0.0, min(battery_kwh, soc))
        soc_trace.append(round(100.0 * soc / battery_kwh, 1))
        if full_at is None and soc_trace[-1] >= 99.0:
            full_at = hour
    return {
        "soc_pct_by_hour": soc_trace,
        "grid_import_kwh": round(grid_import, 2),
        "grid_export_kwh": round(grid_export, 2),
        "solar_self_consumed_kwh": round(solar_used, 2),
        "battery_full_at": _fmt_hour(full_at) if full_at is not None else None,
        "end_soc_pct": soc_trace[-1],
    }


def build_advice(forecast_kw, battery_kwh=10.0):
    """Human-readable recommendations derived from tomorrow's forecast."""
    total = sum(forecast_kw)
    window = best_heavy_load_window(forecast_kw)
    battery = simulate_battery(forecast_kw, battery_kwh=battery_kwh)
    peak_hour = max(range(24), key=lambda h: forecast_kw[h])
    runnable = [name for name, kw in HEAVY_LOADS if kw <= window["avg_kw"]]
    tips = [
        f"Expected generation tomorrow: {total:.1f} kWh, peaking at "
        f"{forecast_kw[peak_hour]:.2f} kW around {_fmt_hour(peak_hour)}.",
        f"Run heavy loads between {window['label']} "
        f"(~{window['avg_kw']:.2f} kW average solar in that window).",
    ]
    if runnable:
        tips.append("Comfortably solar-powered in that window: "
                    + ", ".join(runnable) + ".")
    if battery["battery_full_at"]:
        tips.append(f"Battery should be full by {battery['battery_full_at']}; "
                    "shift extra loads to the afternoon instead of exporting.")
    else:
        tips.append(f"Battery ends the day at {battery['end_soc_pct']:.0f}% -- "
                    "keep evening loads light to stretch backup into the night.")
    tips.append(f"Estimated grid import: {battery['grid_import_kwh']:.1f} kWh; "
                f"export: {battery['grid_export_kwh']:.1f} kWh; "
                f"solar self-consumed: {battery['solar_self_consumed_kwh']:.1f} kWh.")
    return {
        "total_forecast_kwh": round(total, 2),
        "peak_hour": peak_hour,
        "peak_kw": round(forecast_kw[peak_hour], 2),
        "heavy_load_window": window,
        "battery": battery,
        "tips": tips,
    }

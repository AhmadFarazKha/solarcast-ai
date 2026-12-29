# ☀️ SolarCast AI — Rooftop Solar Forecasting with Uncertainty Bands

**Know tomorrow's sunshine before you plan the washing, the water pump and the battery.**

SolarCast AI forecasts hourly rooftop-solar generation for a home in Pakistan, with an honest 80% prediction band — not just a single guess — and turns that forecast into practical decisions: when to run heavy loads, when the battery will fill, and how much grid electricity you will still need tonight.

> ⚠️ **Synthetic data, clearly labelled.** All bundled data is seeded synthetic data that imitates real generation (clear-sky bell curve, monsoon-season cloudiness, heat derate, dust). No real household or plant data is used. The pipeline is built so a real inverter + weather feed can replace the generator without changing the models. Every metric below was measured on a held-out future time slice of that synthetic data — reproducible with one command.

![Forecast vs actual, final test week](outputs/forecast_vs_actual.png)

## Why this matters

Rooftop solar is exploding across Pakistan, but most homes still guess. Run the geyser at the wrong hour and you import expensive grid units; run it at solar peak and it is effectively free. A forecast that only says "2.4 kW at noon" is not enough — a family planning around load-shedding needs the *range*: "1.9–2.5 kW, and here is how often that range was right." That is what SolarCast AI provides.

## Features

- **Clear-sky physics from first principles** — Cooper declination, hour angle, Kasten–Young air mass, Meinel-style transmittance, cell-temperature derate (`solarcast/geometry.py`).
- **Two ML models implemented from scratch** (pure Python stdlib, zero pip installs):
  - Ridge regression via normal equations + Gaussian elimination on standardised features.
  - Histogram gradient boosting over decision stumps, with split-gain feature importances.
  - Blend weight tuned on a calibration slice only (constrained to [0.50, 0.95] so both learners always contribute).
- **Calibrated 80% prediction band** — normalised residual quantiles from the calibration slice; uncertainty scales with available sunlight and collapses to exactly 0 at night (physics guardrail).
- **Honest evaluation** — time-based train/calibration/test split (never shuffled), scored against persistence ("same hour yesterday") and scaled clear-sky baselines.
- **Household advice engine** — best 3-hour heavy-load window, 10 kWh battery SOC simulation against a household load profile, grid import/export estimates.
- **4-language dashboard** (`index.html`) — English | اردو | العربية | 中文, one language at a time, RTL for Urdu/Arabic, choice persisted in `localStorage`, canvas chart with forecast + band + clear-sky ceiling.
- **CLI + charts** — `demo / evaluate / forecast / advise` commands; PNG charts via matplotlib when available, dependency-free SVG fallback otherwise.

## Architecture

```mermaid
flowchart LR
    A[Synthetic weather +<br/>clear-sky geometry] --> B[Feature engineering<br/>14 features incl. lag-24h]
    B --> C[Ridge regression<br/>from scratch]
    B --> D[Gradient boosting stumps<br/>from scratch]
    C --> E[Ensemble blend<br/>weight tuned on calibration]
    D --> E
    E --> F[80% band calibration<br/>residual quantiles]
    F --> G[Hourly forecast<br/>+ uncertainty band]
    G --> H[Advice engine<br/>heavy-load window + battery sim]
    G --> I[Dashboard EN/UR/AR/ZH<br/>+ charts + CSV/JSON]
```

## Measured results (real run, seed 42)

Data: 730 days hourly (17,520 records) for a 5 kW rooftop at Islamabad latitude (33.72°), starting 2025-03-01. Split by time: train 12,247 h → calibration 2,624 h → **test 2,625 h (2026-11-11 … 2027-02-28)**, never touched during training or tuning. Full run takes ~10 seconds.

| Model | MAE (kW) | RMSE (kW) | MAPE daytime | R² |
|---|---|---|---|---|
| **SolarCast ensemble (ridge weight 0.95)** | **0.0257** | **0.0576** | **5.34%** | **0.9941** |
| Ridge only | 0.0257 | 0.0576 | 5.36% | 0.9941 |
| Gradient boosting only | 0.0386 | 0.0824 | 8.20% | 0.9879 |
| Persistence (same hour yesterday) | 0.0668 | 0.1580 | 13.78% | 0.9557 |
| Scaled clear-sky baseline | 0.0653 | 0.1365 | 13.14% | 0.9669 |

- **Skill vs persistence: 63.5% RMSE reduction. Skill vs clear-sky: 57.8%.**
- **80% band coverage on test (daytime): 80.5%** — almost exactly nominal; mean band width 0.125 kW. (All-hours coverage is 91.9%, inflated by exact-zero nights, so daytime is the honest headline.)
- MAPE is computed only over hours generating > 0.2 kW; a percentage error at 0.01 kW means nothing to a household.
- Honest note: ridge nearly matches the ensemble here because the synthetic attenuation process is smooth; the boosting member is kept (weight floor) as a hedge for real, messier weather. On real data the ranking may flip — the calibration-tuned blend adapts automatically.
- Top boosting features by split gain: `clear_sky_kw` (47.1%), `clear_sky_kw_sq` (36.1%), `lag24_kw` (13.2%), `clear_x_cloud2` (1.6%).

![Feature importance](outputs/feature_importance.png)

### Example: tomorrow's forecast + advice (2027-03-01, synthetic)

- Expected generation **15.57 kWh**, peak **2.36 kW** at 12:00 PM.
- Best heavy-load window **11:00 AM – 2:00 PM** (~2.29 kW average solar): washing machine, water pump, iron, inverter AC and geyser all comfortably solar-powered in that window.
- Battery simulation (10 kWh): grid import ≈ **3.28 kWh**, export 0.00 kWh, solar self-consumed 15.57 kWh; battery ends the day at 0%, so evening loads should stay light.

![Tomorrow forecast](outputs/tomorrow_forecast.png)

## Quick start

No dependencies for the core library — Python 3.10+ standard library only. (matplotlib is optional, only for PNG charts; without it, SVG charts are written instead.)

### Windows (PowerShell)

```powershell
git clone https://github.com/AhmadFarazKha/solarcast-ai.git
cd solarcast-ai
python scripts\run_demo.py
python -m unittest discover -s tests -v
```

### Linux / macOS

```bash
git clone https://github.com/AhmadFarazKha/solarcast-ai.git
cd solarcast-ai
python3 scripts/run_demo.py
python3 -m unittest discover -s tests -v
```

Open `index.html` in any browser for the 4-language dashboard (regenerate it after a demo run with `python scripts/build_dashboard.py`).

## Usage

```bash
python -m solarcast demo       # train + evaluate + forecast + advise + write outputs/
python -m solarcast evaluate   # metrics table only
python -m solarcast forecast   # tomorrow, hour by hour, with 80% band
python -m solarcast advise     # heavy-load window + battery advice
python -m solarcast demo --capacity-kw 10 --battery-kwh 15 --seed 7
```

Outputs land in `outputs/`: `results.json`, `tomorrow_forecast.csv`, and the three charts above.

## Project structure

```
solarcast/
  geometry.py   clear-sky solar physics from first principles
  data.py       seeded SYNTHETIC hourly data generator (labelled)
  models.py     ridge + gradient-boosting stumps, from scratch
  forecast.py   time split, blend tuning, band calibration, pipeline
  advice.py     heavy-load window + battery simulation + tips
  metrics.py    MAE / RMSE / MAPE / R2 / skill / coverage / quantile
  charts.py     matplotlib PNGs with stdlib SVG fallback
  cli.py        demo / evaluate / forecast / advise
scripts/        run_demo.py, build_dashboard.py, dashboard_template.html
tests/          36 unit tests (geometry, data, models, metrics, pipeline, advice)
index.html      4-language dashboard with embedded measured results
outputs/        results.json, tomorrow_forecast.csv, chart PNGs
media/          demo video
```

## Tests

36 unit tests, all passing (`python -m unittest discover -s tests -v`, ~6 s): solar geometry edge cases, synthetic-data determinism and bounds, metric known-values, both models actually learning (ridge coefficients have the physically correct signs; boosting importances sum to 1), ensemble clipping, advice/battery energy balance, and end-to-end pipeline checks including band coverage near nominal and zero night forecasts.

## Limitations (honest)

- **Synthetic data.** Real clouds, soiling, shading, inverter clipping and sensor faults will raise errors; the 5.34% MAPE will not transfer unchanged to a real roof. The value proven here is the pipeline, calibration method and evaluation discipline.
- Weather *forecast* inputs are synthetic noisy versions of actuals; a real deployment needs a weather API (e.g. Open-Meteo) and its forecast errors differ.
- Clear-sky model is a documented simplification (no longitude/equation-of-time correction, no horizon shading, fixed tilt assumed horizontal).
- Single-site, hourly, day-ahead horizon only; no satellite imagery, no multi-site pooling, no price/tariff optimisation yet.
- Household load profile is a typical synthetic shape, not metered data.

## Roadmap

1. Real data adapter: Open-Meteo forecast + inverter CSV import, same feature contract.
2. Quantile gradient boosting (pinball loss) to compare against residual-quantile bands.
3. Tariff-aware advice (peak/off-peak units, net-metering export value in PKR).
4. Multi-city calibration (Karachi, Lahore, Peshawar, Quetta) and per-roof tilt/azimuth.
5. Lightweight REST API (stdlib `http.server`) + PWA install for the dashboard.

## Credits & licenses

- Solar geometry: Cooper (1969) declination; Kasten & Young (1989) air mass; Meinel-style broadband transmittance — standard textbook relations, reimplemented here.
- All code in this repository is original, written for this project. No third-party code or data is bundled.
- Optional chart rendering uses matplotlib (BSD-style license) only if already installed; it is not required.
- License: MIT (see `LICENSE`).

## Author

**Ahmad Faraz Khan** — Senior Full-Stack AI Engineer, Islamabad, Pakistan.
GitHub: [AhmadFarazKha](https://github.com/AhmadFarazKha) · Open to AI/ML roles — remote worldwide and Islamabad/Rawalpindi/Pakistan.

"""End-to-end pipeline: synthetic data -> train/calibrate/test -> forecast.

Time-based split (never shuffled -- shuffling a time series leaks the
future): first 70% train, next 15% calibration (prediction-band residuals),
final 15% held-out test. After honest evaluation the ensemble is refit on
train+calibration to forecast the next day, keeping the calibrated band.
"""
from . import metrics
from .data import DEFAULT_CAPACITY_KW, DEFAULT_LAT, generate_series
from .models import EnsembleForecaster, build_features


def _night_clip(preds, kept):
    """Physics guardrail: no clear-sky irradiance means exactly 0 kW."""
    return [0.0 if r["clear_sky_kw"] <= 0 else p
            for p, r in zip(preds, kept)]


def _band_scale(clear_sky_kw):
    """Uncertainty grows with available sunlight; near-zero at night."""
    return 0.15 + clear_sky_kw


def calibrate_band(model, X, y, kept):
    """80% prediction band from normalised calibration residuals."""
    preds = model.predict(X)
    normalised = [(a - p) / _band_scale(r["clear_sky_kw"])
                  for a, p, r in zip(y, preds, kept)]
    return metrics.quantile(normalised, 0.10), metrics.quantile(normalised, 0.90)


def apply_band(preds, kept, band, capacity_kw=DEFAULT_CAPACITY_KW):
    q_lo, q_hi = band
    lower, upper = [], []
    for p, r in zip(preds, kept):
        s = _band_scale(r["clear_sky_kw"])
        if r["clear_sky_kw"] <= 0:
            lower.append(0.0)
            upper.append(0.0)
            continue
        lower.append(max(0.0, p + q_lo * s))
        upper.append(min(capacity_kw, p + q_hi * s))
    return lower, upper


def run_pipeline(days=730, seed=42, lat_deg=DEFAULT_LAT,
                 capacity_kw=DEFAULT_CAPACITY_KW):
    """Train, evaluate honestly, and forecast the day after the data ends."""
    records = generate_series(days=days, seed=seed, lat_deg=lat_deg,
                              capacity_kw=capacity_kw)
    X, y, kept = build_features(records)
    n = len(X)
    i_cal, i_test = int(n * 0.70), int(n * 0.85)
    X_tr, y_tr, k_tr = X[:i_cal], y[:i_cal], kept[:i_cal]
    X_ca, y_ca, k_ca = X[i_cal:i_test], y[i_cal:i_test], kept[i_cal:i_test]
    X_te, y_te, k_te = X[i_test:], y[i_test:], kept[i_test:]

    model = EnsembleForecaster(capacity_kw=capacity_kw).fit(X_tr, y_tr)
    # Tune the ensemble blend weight on the calibration slice only (the test
    # slice stays untouched until final scoring). The weight is constrained
    # to [0.50, 0.95] so both learners always contribute -- a small hedge
    # against distribution shift when real weather replaces synthetic data.
    ridge_ca = model.ridge.predict(X_ca)
    boost_ca = model.boosting.predict(X_ca)
    best_weight, best_rmse = 0.5, None
    for step in range(10, 20):
        w = step / 20.0
        blended = [max(0.0, min(capacity_kw, w * r + (1 - w) * b))
                   for r, b in zip(ridge_ca, boost_ca)]
        score = metrics.rmse(y_ca, blended)
        if best_rmse is None or score < best_rmse:
            best_weight, best_rmse = w, score
    model.ridge_weight = best_weight
    band = calibrate_band(model, X_ca, y_ca, k_ca)

    preds = _night_clip(model.predict(X_te), k_te)
    ridge_preds = _night_clip([max(0.0, min(capacity_kw, p))
                               for p in model.ridge.predict(X_te)], k_te)
    boost_preds = _night_clip([max(0.0, min(capacity_kw, p))
                               for p in model.boosting.predict(X_te)], k_te)
    lower, upper = apply_band(preds, k_te, band, capacity_kw)

    # Baselines: persistence (same hour yesterday) and scaled clear-sky.
    persistence = [row[10] for row in X_te]  # lag24 feature
    train_daytime = [(r["clear_sky_kw"], t) for r, t in zip(k_tr, y_tr)
                     if r["clear_sky_kw"] > 0.05]
    clear_factor = (sum(t for _, t in train_daytime)
                    / sum(c for c, _ in train_daytime))
    clear_baseline = [clear_factor * r["clear_sky_kw"] for r in k_te]

    def score(p):
        return {"mae_kw": round(metrics.mae(y_te, p), 4),
                "rmse_kw": round(metrics.rmse(y_te, p), 4),
                "mape_pct_daytime": round(metrics.mape(y_te, p), 2),
                "r2": round(metrics.r2(y_te, p), 4)}

    results = {
        "synthetic_data": True,
        "seed": seed,
        "days": days,
        "latitude_deg": lat_deg,
        "capacity_kw": capacity_kw,
        "split": {"train_hours": len(X_tr), "calibration_hours": len(X_ca),
                  "test_hours": len(X_te),
                  "test_start_date": k_te[0]["date"],
                  "test_end_date": k_te[-1]["date"]},
        "ensemble": score(preds),
        "ridge_only": score(ridge_preds),
        "boosting_only": score(boost_preds),
        "persistence_baseline": score(persistence),
        "clear_sky_baseline": score(clear_baseline),
        "clear_sky_scale_factor": round(clear_factor, 4),
        "ensemble_ridge_weight": best_weight,
        "skill_vs_persistence": round(metrics.skill_score(
            metrics.rmse(y_te, preds), metrics.rmse(y_te, persistence)), 4),
        "skill_vs_clear_sky": round(metrics.skill_score(
            metrics.rmse(y_te, preds), metrics.rmse(y_te, clear_baseline)), 4),
        "band_80pct_coverage_daytime": round(metrics.interval_coverage(
            [a for a, r in zip(y_te, k_te) if r["clear_sky_kw"] > 0],
            [lo for lo, r in zip(lower, k_te) if r["clear_sky_kw"] > 0],
            [hi for hi, r in zip(upper, k_te) if r["clear_sky_kw"] > 0]), 4),
        "band_80pct_coverage_all_hours": round(
            metrics.interval_coverage(y_te, lower, upper), 4),
        "band_80pct_mean_width_kw": round(
            sum(u - l for l, u in zip(lower, upper)) / len(lower), 4),
        "feature_importances": {k: round(v, 4) for k, v in sorted(
            model.boosting.importances_.items(),
            key=lambda kv: -kv[1])},
        "ridge_coefficients": {k: round(v, 4) for k, v in
                               model.ridge.coefficients().items()},
    }

    # Refit on train+calibration for the next-day forecast (band unchanged).
    final_model = EnsembleForecaster(capacity_kw=capacity_kw,
                                     ridge_weight=best_weight).fit(
        X_tr + X_ca, y_tr + y_ca)
    # "Tomorrow": one extra synthetic day generated with a fresh seed; only
    # its weather *forecast* fields are used as model inputs.
    tomorrow_records = generate_series(days=days + 1, seed=seed,
                                       lat_deg=lat_deg,
                                       capacity_kw=capacity_kw)[-24:]
    extended = records + tomorrow_records
    X_all, _, kept_all = build_features(extended)
    X_tomorrow, kept_tomorrow = X_all[-24:], kept_all[-24:]
    tomorrow_preds = _night_clip(final_model.predict(X_tomorrow),
                                 kept_tomorrow)
    t_lower, t_upper = apply_band(tomorrow_preds, kept_tomorrow, band,
                                  capacity_kw)
    tomorrow = [{
        "hour": r["hour"],
        "forecast_kw": round(p, 3),
        "lower_kw": round(lo, 3),
        "upper_kw": round(hi, 3),
        "clear_sky_kw": r["clear_sky_kw"],
        "cloud_forecast": r["cloud_forecast"],
    } for r, p, lo, hi in zip(kept_tomorrow, tomorrow_preds, t_lower, t_upper)]

    test_slice = [{
        "date": r["date"], "hour": r["hour"], "actual_kw": a,
        "forecast_kw": round(p, 3), "lower_kw": round(lo, 3),
        "upper_kw": round(hi, 3),
    } for r, a, p, lo, hi in zip(k_te, y_te, preds, lower, upper)]

    return {"results": results, "tomorrow": tomorrow,
            "tomorrow_date": kept_tomorrow[0]["date"],
            "test_slice": test_slice, "records": records}

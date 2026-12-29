"""Command-line interface: python -m solarcast {demo,evaluate,forecast,advise}."""
import argparse
import csv
import json
import os

from .advice import build_advice
from .forecast import run_pipeline


def _print_results(results):
    e = results["ensemble"]
    print("=" * 68)
    print("SolarCast AI - rooftop solar forecasting (SYNTHETIC seeded data)")
    print("=" * 68)
    s = results["split"]
    print(f"Split (time-based): train {s['train_hours']}h | "
          f"calibration {s['calibration_hours']}h | test {s['test_hours']}h "
          f"({s['test_start_date']} .. {s['test_end_date']})")
    print(f"Ensemble   MAE {e['mae_kw']:.3f} kW | RMSE {e['rmse_kw']:.3f} kW | "
          f"MAPE(daytime) {e['mape_pct_daytime']:.1f}% | R2 {e['r2']:.3f}")
    for label, key in (("Ridge only", "ridge_only"),
                       ("Boosting only", "boosting_only"),
                       ("Persistence (yesterday)", "persistence_baseline"),
                       ("Scaled clear-sky", "clear_sky_baseline")):
        m = results[key]
        print(f"{label:<26} MAE {m['mae_kw']:.3f} kW | "
              f"RMSE {m['rmse_kw']:.3f} kW | R2 {m['r2']:.3f}")
    print(f"Skill vs persistence: {results['skill_vs_persistence'] * 100:.1f}%"
          f" | vs clear-sky: {results['skill_vs_clear_sky'] * 100:.1f}% "
          "(RMSE reduction)")
    print(f"80% band coverage on test (daytime): "
          f"{results['band_80pct_coverage_daytime'] * 100:.1f}% "
          f"(mean width {results['band_80pct_mean_width_kw']:.3f} kW)")


def _print_tomorrow(tomorrow, date_str):
    print(f"\nTomorrow ({date_str}) hourly forecast:")
    print(" Hour   Forecast   80% band        Clear-sky   Cloud fcst")
    for r in tomorrow:
        print(f" {r['hour']:>4}:00  {r['forecast_kw']:>6.2f} kW  "
              f"[{r['lower_kw']:.2f}, {r['upper_kw']:.2f}] kW  "
              f"{r['clear_sky_kw']:>7.2f} kW   {r['cloud_forecast'] * 100:>5.0f}%")


def _print_advice(advice):
    print("\nHousehold advice:")
    for tip in advice["tips"]:
        print(f"  - {tip}")
    soc = advice["battery"]["soc_pct_by_hour"]
    print("  Battery SOC % by hour: " + " ".join(f"{v:.0f}" for v in soc))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="solarcast",
        description="SolarCast AI: ML solar-generation forecasting with "
                    "uncertainty bands (synthetic seeded data).")
    parser.add_argument("command", nargs="?", default="demo",
                        choices=["demo", "evaluate", "forecast", "advise"])
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--capacity-kw", type=float, default=5.0)
    parser.add_argument("--battery-kwh", type=float, default=10.0)
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args(argv)

    out = run_pipeline(days=args.days, seed=args.seed,
                       capacity_kw=args.capacity_kw)
    results, tomorrow = out["results"], out["tomorrow"]
    advice = build_advice([r["forecast_kw"] for r in tomorrow],
                          battery_kwh=args.battery_kwh)

    if args.command in ("demo", "evaluate"):
        _print_results(results)
    if args.command in ("demo", "forecast"):
        _print_tomorrow(tomorrow, out["tomorrow_date"])
    if args.command in ("demo", "advise"):
        _print_advice(advice)

    if args.command == "demo":
        os.makedirs(args.out_dir, exist_ok=True)
        payload = dict(results)
        payload["tomorrow_date"] = out["tomorrow_date"]
        payload["tomorrow"] = tomorrow
        payload["advice"] = advice
        with open(os.path.join(args.out_dir, "results.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        with open(os.path.join(args.out_dir, "tomorrow_forecast.csv"), "w",
                  newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(tomorrow[0].keys()))
            writer.writeheader()
            writer.writerows(tomorrow)
        from .charts import make_charts
        chart_paths = make_charts(out["test_slice"], tomorrow,
                                  results["feature_importances"],
                                  args.out_dir)
        print(f"\nWrote {args.out_dir}/results.json, "
              f"{args.out_dir}/tomorrow_forecast.csv and charts: "
              + ", ".join(chart_paths))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Chart generation: matplotlib PNGs when available, SVG fallback otherwise.

The core library is stdlib-only; charts are an optional extra. If matplotlib
is installed we render polished PNGs; otherwise we write dependency-free SVG
line charts so the demo still produces visuals on a bare Python install.
"""
import os


def _svg_line_chart(path, series, title, y_label, width=1100, height=460):
    """series: list of (label, colour, [values]) sharing an x index."""
    all_values = [v for _, _, vals in series for v in vals]
    y_max = max(all_values) * 1.1 or 1.0
    n = max(len(vals) for _, _, vals in series)
    left, right, top, bottom = 70, 20, 50, 50
    plot_w, plot_h = width - left - right, height - top - bottom

    def px(i):
        return left + plot_w * i / max(1, n - 1)

    def py(v):
        return top + plot_h * (1 - v / y_max)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
             f'height="{height}" font-family="sans-serif">',
             f'<rect width="{width}" height="{height}" fill="#0b1220"/>',
             f'<text x="{left}" y="30" fill="#fbbf24" font-size="20" '
             f'font-weight="bold">{title}</text>',
             f'<text x="18" y="{top + plot_h / 2}" fill="#cbd5e1" '
             f'font-size="13" transform="rotate(-90 18 {top + plot_h / 2})" '
             f'text-anchor="middle">{y_label}</text>']
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        v = y_max * frac
        parts.append(f'<line x1="{left}" y1="{py(v):.1f}" x2="{width - right}" '
                     f'y2="{py(v):.1f}" stroke="#1e293b"/>')
        parts.append(f'<text x="{left - 8}" y="{py(v) + 4:.1f}" fill="#94a3b8" '
                     f'font-size="12" text-anchor="end">{v:.1f}</text>')
    for idx, (label, colour, vals) in enumerate(series):
        points = " ".join(f"{px(i):.1f},{py(v):.1f}" for i, v in enumerate(vals))
        parts.append(f'<polyline points="{points}" fill="none" '
                     f'stroke="{colour}" stroke-width="2.2"/>')
        lx = left + idx * 240
        parts.append(f'<line x1="{lx}" y1="{height - 22}" x2="{lx + 26}" '
                     f'y2="{height - 22}" stroke="{colour}" stroke-width="3"/>')
        parts.append(f'<text x="{lx + 32}" y="{height - 18}" fill="#e2e8f0" '
                     f'font-size="13">{label}</text>')
    parts.append("</svg>")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(parts))
    return path


def make_charts(test_slice, tomorrow, importances, out_dir):
    """Write forecast-vs-actual, tomorrow, and importance charts.

    Returns a list of written file paths (PNG via matplotlib if importable,
    else SVG). Data passed in must come from a real pipeline run.
    """
    os.makedirs(out_dir, exist_ok=True)
    week = test_slice[-24 * 7:]
    actual = [r["actual_kw"] for r in week]
    forecast = [r["forecast_kw"] for r in week]
    lower = [r["lower_kw"] for r in week]
    upper = [r["upper_kw"] for r in week]
    tomorrow_kw = [r["forecast_kw"] for r in tomorrow]
    tomorrow_clear = [r["clear_sky_kw"] for r in tomorrow]
    top_features = list(importances.items())[:8]

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        paths = [
            _svg_line_chart(
                os.path.join(out_dir, "forecast_vs_actual.svg"),
                [("Actual (synthetic)", "#38bdf8", actual),
                 ("Forecast", "#fbbf24", forecast),
                 ("80% band upper", "#64748b", upper),
                 ("80% band lower", "#64748b", lower)],
                "SolarCast AI - last test week: forecast vs actual",
                "Power (kW)"),
            _svg_line_chart(
                os.path.join(out_dir, "tomorrow_forecast.svg"),
                [("Forecast", "#fbbf24", tomorrow_kw),
                 ("Clear-sky ceiling", "#38bdf8", tomorrow_clear)],
                "SolarCast AI - tomorrow hourly forecast", "Power (kW)"),
        ]
        return paths

    plt.rcParams.update({"figure.facecolor": "#0b1220",
                         "axes.facecolor": "#0b1220",
                         "text.color": "#e2e8f0",
                         "axes.labelcolor": "#e2e8f0",
                         "xtick.color": "#94a3b8", "ytick.color": "#94a3b8",
                         "axes.edgecolor": "#334155",
                         "grid.color": "#1e293b"})
    paths = []

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    x = range(len(week))
    ax.fill_between(x, lower, upper, color="#fbbf24", alpha=0.18,
                    label="80% prediction band")
    ax.plot(x, actual, color="#38bdf8", lw=1.6, label="Actual (synthetic)")
    ax.plot(x, forecast, color="#fbbf24", lw=1.6, label="Forecast")
    ax.set_title("SolarCast AI - final test week: forecast vs actual",
                 color="#fbbf24", fontweight="bold", loc="left")
    ax.set_ylabel("Power (kW)")
    ax.set_xlabel("Hour of test week")
    ax.grid(True, alpha=0.5)
    ax.legend(facecolor="#0b1220", edgecolor="#334155")
    fig.tight_layout()
    p = os.path.join(out_dir, "forecast_vs_actual.png")
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=150)
    hours = [r["hour"] for r in tomorrow]
    ax.fill_between(hours, [r["lower_kw"] for r in tomorrow],
                    [r["upper_kw"] for r in tomorrow],
                    color="#fbbf24", alpha=0.18, label="80% prediction band")
    ax.plot(hours, tomorrow_clear, color="#38bdf8", lw=1.8, ls="--",
            label="Clear-sky ceiling")
    ax.plot(hours, tomorrow_kw, color="#fbbf24", lw=2.4, marker="o", ms=3,
            label="Forecast")
    ax.set_title("SolarCast AI - tomorrow hourly forecast (synthetic weather)",
                 color="#fbbf24", fontweight="bold", loc="left")
    ax.set_ylabel("Power (kW)")
    ax.set_xlabel("Hour of day")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(True, alpha=0.5)
    ax.legend(facecolor="#0b1220", edgecolor="#334155")
    fig.tight_layout()
    p = os.path.join(out_dir, "tomorrow_forecast.png")
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(9, 4.4), dpi=150)
    names = [k for k, _ in reversed(top_features)]
    vals = [v * 100 for _, v in reversed(top_features)]
    ax.barh(names, vals, color="#f59e0b")
    ax.set_title("Gradient-boosting feature importance (% of split gain)",
                 color="#fbbf24", fontweight="bold", loc="left")
    ax.set_xlabel("% of total gain")
    ax.grid(True, axis="x", alpha=0.5)
    fig.tight_layout()
    p = os.path.join(out_dir, "feature_importance.png")
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths

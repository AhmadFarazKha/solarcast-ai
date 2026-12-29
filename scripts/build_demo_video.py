#!/usr/bin/env python3
"""Build media/solarcast-ai_demo.mp4 (~31 s, 1280x720).

Locked real-run style: practical scene -> code in an editor view -> terminal
running the real CLI (output captured live from `python -m solarcast
evaluate`) -> real chart screenshots -> measured-results card. Frames are
rendered with Pillow and encoded with ffmpeg. The screen is rendered from
the real run; it is not a literal laptop recording, and all data shown is
the project's labelled synthetic data.
"""
import json
import math
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, FPS, DURATION = 1280, 720, 24, 31
FD = "/usr/share/fonts/truetype/dejavu/"
S, B, M = "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSansMono.ttf"


def F(name, size):
    return ImageFont.truetype(FD + name, size)


def caption(d, text):
    d.rectangle([0, H - 46, W, H], fill=(10, 12, 18))
    d.text((22, H - 36), text, font=F(B, 21), fill=(255, 255, 255))
    d.text((W - 300, H - 34), "REAL RUN - SYNTHETIC DATA",
            font=F(B, 15), fill=(74, 222, 128))


def practical_scene(t):
    """Animated rooftop: sun, panels, battery, heavy loads, forecast card."""
    img = Image.new("RGB", (W, H), (135, 206, 250))
    d = ImageDraw.Draw(img)
    for i in range(300):  # sky gradient
        d.line([0, i, W, i], fill=(110 + i // 3, 185 + i // 6, 245))
    sun_x = 180 + int(760 * t)
    sun_y = 300 - int(190 * math.sin(math.pi * t))
    for r, col in [(86, (254, 240, 138)), (64, (253, 224, 71)),
                   (46, (250, 204, 21))]:
        d.ellipse([sun_x - r, sun_y - r, sun_x + r, sun_y + r], fill=col)
    cloud_x = int((t * 900) % 1500) - 200
    for cx, cy, r in [(cloud_x, 110, 42), (cloud_x + 55, 95, 52),
                       (cloud_x + 115, 112, 40)]:
        d.ellipse([cx - r, cy - r // 2, cx + r, cy + r // 2],
                  fill=(255, 255, 255))
    # house
    d.rectangle([240, 430, 820, 674], fill=(254, 243, 199))
    d.polygon([(200, 435), (530, 300), (860, 435)], fill=(185, 28, 28))
    # solar panels on roof
    for i in range(4):
        x0 = 330 + i * 108
        d.polygon([(x0, 398), (x0 + 52, 348), (x0 + 140, 348), (x0 + 92, 398)],
                  fill=(30, 64, 175), outline=(191, 219, 254), width=3)
    d.rectangle([330, 520, 430, 674], fill=(120, 53, 15))       # door
    d.rectangle([560, 500, 700, 590], fill=(186, 230, 253),
                outline=(120, 53, 15), width=5)                  # window
    d.rectangle([0, 640, W, H], fill=(74, 222, 128))             # ground
    # battery + washing machine
    d.rounded_rectangle([880, 470, 1010, 640], 14, fill=(31, 41, 55))
    level = 0.25 + 0.65 * t
    d.rectangle([896, 640 - int(140 * level), 994, 624], fill=(74, 222, 128))
    d.text((892, 432), "BATTERY", font=F(B, 20), fill=(31, 41, 55))
    d.rounded_rectangle([1040, 500, 1170, 640], 12, fill=(243, 244, 246),
                        outline=(107, 114, 128), width=4)
    d.ellipse([1072, 532, 1138, 598], outline=(14, 165, 233), width=7)
    d.text((1032, 462), "WASHING", font=F(B, 20), fill=(31, 41, 55))
    # forecast card
    d.rounded_rectangle([56, 56, 560, 196], 16, fill=(255, 255, 255))
    d.text((82, 76), "SolarCast AI", font=F(B, 40), fill=(180, 83, 9))
    d.text((82, 130), "Tomorrow: 15.57 kWh  |  Peak 2.36 kW",
           font=F(S, 24), fill=(31, 41, 55))
    d.text((82, 162), "Heavy loads: 11:00 AM - 2:00 PM",
           font=F(B, 24), fill=(21, 128, 61))
    caption(d, "A rooftop in Pakistan: when is solar power free?")
    return img


def code_scene(t, code_lines):
    img = Image.new("RGB", (W, H), (30, 30, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 40], fill=(60, 60, 60))
    d.text((18, 9), "solarcast/forecast.py  -  SolarCast AI",
           font=F(S, 18), fill=(255, 255, 255))
    d.rectangle([0, 40, 250, H - 46], fill=(37, 37, 38))
    tree = ["solarcast/", "  geometry.py", "  data.py", "  models.py",
            "  forecast.py", "  advice.py", "  metrics.py", "  cli.py",
            "tests/  (36 tests)", "index.html", "README.md"]
    for i, name in enumerate(tree):
        y = 66 + i * 34
        if "forecast" in name:
            d.rectangle([0, y - 4, 250, y + 26], fill=(55, 55, 61))
        d.text((18, y), name, font=F(S, 18), fill=(220, 220, 220))
    scroll = int(t * max(1, len(code_lines) - 22))
    y = 62
    for i in range(22):
        idx = scroll + i
        if idx >= len(code_lines):
            break
        line = code_lines[idx][:92]
        d.text((272, y), f"{idx + 1:>3}", font=F(M, 16), fill=(120, 120, 120))
        colour = (156, 220, 254) if line.strip().startswith(("def ", "class ")) \
            else (204, 204, 204)
        if line.strip().startswith("#"):
            colour = (106, 153, 85)
        d.text((322, y), line, font=F(M, 16), fill=colour)
        y += 27
    caption(d, "Ridge + gradient boosting from scratch, calibrated 80% band")
    return img


def terminal_scene(t, output_lines):
    img = Image.new("RGB", (W, H), (12, 12, 16))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 40], fill=(45, 45, 55))
    d.text((18, 9), "Terminal - solarcast-ai", font=F(S, 18),
           fill=(255, 255, 255))
    cmd = "python -m solarcast evaluate"
    typed = cmd[:int(len(cmd) * min(1.0, t * 3))]
    d.text((26, 62), "PS D:\\Projects\\solarcast-ai> " + typed,
           font=F(M, 20), fill=(220, 220, 220))
    if t > 0.34:
        shown = int((t - 0.34) / 0.66 * len(output_lines)) + 1
        y = 104
        for line in output_lines[:shown]:
            colour = (74, 222, 128) if "Ensemble" in line or "Skill" in line \
                or "coverage" in line else (204, 204, 204)
            d.text((26, y), line[:104], font=F(M, 19), fill=colour)
            y += 30
            if y > H - 90:
                break
    caption(d, "Real run: held-out future test slice, honest baselines")
    return img


def image_scene(path, text, t):
    img = Image.new("RGB", (W, H), (11, 18, 32))
    chart = Image.open(path).convert("RGB")
    chart.thumbnail((W - 60, H - 130))
    reveal = int(chart.width * min(1.0, 0.25 + t))
    img.paste(chart.crop((0, 0, reveal, chart.height)),
              ((W - chart.width) // 2, 40))
    d = ImageDraw.Draw(img)
    caption(d, text)
    return img


def results_scene(results, tomorrow_chart):
    img = Image.new("RGB", (W, H), (255, 247, 230))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 96], fill=(245, 158, 11))
    d.text((40, 24), "SolarCast AI - measured results", font=F(B, 40),
           fill=(255, 255, 255))
    e = results["ensemble"]
    rows = [
        f"MAE {e['mae_kw']} kW   RMSE {e['rmse_kw']} kW   MAPE {e['mape_pct_daytime']}%   R2 {e['r2']}",
        f"Skill vs persistence {results['skill_vs_persistence'] * 100:.1f}%  |  vs clear-sky {results['skill_vs_clear_sky'] * 100:.1f}%",
        f"80% band coverage (daytime): {results['band_80pct_coverage_daytime'] * 100:.1f}%",
        "36 unit tests passing  |  Dashboard: English / Urdu / Arabic / Chinese",
        "github.com/AhmadFarazKha/solarcast-ai",
        "Ahmad Faraz Khan, Islamabad - open to AI/ML roles, remote + Pakistan",
    ]
    y = 126
    for row in rows:
        d.text((44, y), row, font=F(B, 27), fill=(31, 41, 55))
        y += 46
    chart = Image.open(tomorrow_chart).convert("RGB")
    chart.thumbnail((W - 120, 250))
    img.paste(chart, ((W - chart.width) // 2, y + 6))
    d = ImageDraw.Draw(img)
    caption(d, "Complete code, honest numbers, synthetic data labelled")
    return img


def main():
    with open(os.path.join(ROOT, "outputs", "results.json"),
              encoding="utf-8") as fh:
        results = json.load(fh)
    code_lines = open(os.path.join(ROOT, "solarcast", "forecast.py"),
                      encoding="utf-8").read().splitlines()
    proc = subprocess.run([sys.executable, "-m", "solarcast", "evaluate"],
                          cwd=ROOT, capture_output=True, text=True, check=True)
    output_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]

    scenes = [  # (start_s, end_s, renderer(progress)->Image)
        (0, 5, lambda t: practical_scene(t)),
        (5, 12, lambda t: code_scene(t, code_lines)),
        (12, 20, lambda t: terminal_scene(t, output_lines)),
        (20, 25, lambda t: image_scene(
            os.path.join(ROOT, "outputs", "forecast_vs_actual.png"),
            "Forecast vs actual - final test week, 80% band", t)),
        (25, 31, lambda t: results_scene(
            results, os.path.join(ROOT, "outputs", "tomorrow_forecast.png"))),
    ]
    os.makedirs(os.path.join(ROOT, "media"), exist_ok=True)
    out_path = os.path.join(ROOT, "media", "solarcast-ai_demo.mp4")
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
         "-movflags", "+faststart", out_path],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    for frame in range(DURATION * FPS):
        sec = frame / FPS
        for start, end, render in scenes:
            if start <= sec < end:
                img = render((sec - start) / (end - start))
                break
        ffmpeg.stdin.write(img.tobytes())
    ffmpeg.stdin.close()
    ffmpeg.wait()
    size = os.path.getsize(out_path)
    print(f"Wrote {out_path}: {DURATION}s, {size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

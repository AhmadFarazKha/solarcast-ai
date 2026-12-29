#!/usr/bin/env python3
"""Inject outputs/results.json into the dashboard template -> index.html.

Run scripts/run_demo.py first so results.json holds a real measured run.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with open(os.path.join(ROOT, "outputs", "results.json"),
              encoding="utf-8") as fh:
        data = json.load(fh)
    with open(os.path.join(ROOT, "scripts", "dashboard_template.html"),
              encoding="utf-8") as fh:
        template = fh.read()
    html = template.replace("__DATA__", json.dumps(data))
    out = os.path.join(ROOT, "index.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"Wrote {out} ({len(html)} bytes) from measured results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

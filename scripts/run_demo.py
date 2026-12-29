#!/usr/bin/env python3
"""Run the full SolarCast AI demo (train, evaluate, forecast, advise, charts)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from solarcast.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["demo"]))

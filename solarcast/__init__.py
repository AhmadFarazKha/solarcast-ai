"""SolarCast AI -- ML solar-generation forecasting with uncertainty bands.

Pure Python stdlib. All bundled data is synthetic and seeded; see README.
Author: Ahmad Faraz Khan, Islamabad.
"""
from .forecast import run_pipeline
from .advice import build_advice

__version__ = "1.0.0"
__all__ = ["run_pipeline", "build_advice", "__version__"]

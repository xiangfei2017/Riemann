"""Use the local ``src`` layout when ``adnn`` is not installed."""

import importlib.util
import sys
from pathlib import Path

if importlib.util.find_spec("adnn") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

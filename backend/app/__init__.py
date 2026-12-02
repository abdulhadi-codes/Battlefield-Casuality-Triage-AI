"""Backend package. Importing anything under backend.app first puts ml/ on sys.path."""
import sys
from pathlib import Path

_ML_DIR = Path(__file__).resolve().parents[2] / "ml"
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))
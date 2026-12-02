"""
Path resolution, following the same pattern used in ml/preprocess.py etc.
after the FileNotFoundError bug fix: resolved from this file's own
location, never from wherever the process happens to be invoked from.
"""

from pathlib import Path

# backend/app/core/paths.py -> parents: core, app, backend, PROJECT_ROOT
PROJECT_ROOT = Path(__file__).resolve().parents[3]
ML_DIR = PROJECT_ROOT / "ml"
MODEL_PATH = PROJECT_ROOT / "ml" / "artifacts" / "severity_model.joblib"

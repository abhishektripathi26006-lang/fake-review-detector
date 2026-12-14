"""Shared paths and constants."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

DEFAULT_MODEL = MODEL_DIR / "baseline.joblib"

RANDOM_STATE = 42

TEXT_COL = "text"
LABEL_COL = "label"
CATEGORY_COL = "category"

# Binary framing: 1 = fake / deceptive, 0 = genuine.
LABEL_FAKE = 1
LABEL_GENUINE = 0

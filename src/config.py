from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CLAIMS_CSV = DATA_DIR / "claims.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
REPORT_PATH = ARTIFACTS_DIR / "evaluation_report.md"

TARGET = "status"
CLASSES = ["Paid", "Partially_Paid", "Denied"]
POSITIVE_CLASS = "Denied"

# What the model is allowed to see, and what the API accepts. `denial_reason` is
# in the CSV but stays out: it only exists after a claim is denied.
CATEGORICAL_FEATURES = ["payer", "provider", "cpt_code", "diagnosis_code"]
NUMERIC_FEATURES = ["billed_amount", "patient_age"]
RAW_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Added by src/features.py.
ENGINEERED_NUMERIC_FEATURES = [
    "payer_denial_rate",
    "provider_denial_rate",
    "billed_vs_cpt_median",
    "log_billed_amount",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2

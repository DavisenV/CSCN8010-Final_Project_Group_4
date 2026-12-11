"""
WP4 - Paths and constants shared by the app and the recommender.

Plain values only: nothing heavy is imported here.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Trained models (notebooks 04 and 05)
ENERGY_MODEL_DIR = PROJECT_ROOT / "model" / "energy_predictor"
ANOMALY_MODEL_PATH = (
    PROJECT_ROOT / "model" / "anomaly_detector" / "anomaly_detector.joblib"
)

# Recommender thresholds, chosen in notebooks/training_notebooks/06_prompt_optimizer.ipynb
MIN_ORIGINAL_TOKENS = (
    100  # predicted answer of the original below this -> no suggestion
)
MIN_SIMILARITY = 0.85  # cosine similarity: original prompt vs. rewrite
MIN_SAVING_PCT = 20.0  # a rewrite must save at least this much predicted energy
MAX_SUGGESTIONS = 3
# False: offer only the length limit we measured (notebook 02). Set True once WP7 has measured
# the other limits and confirmed their savings.
USE_UNMEASURED_LIMITS = False

# Web app: limits on what the API accepts, start-up and port
MAX_PROMPT_CHARS = 100_000
MAX_N_PARAMS = 1e13  # 10 trillion parameters: anything larger is a typo
WARMUP_PROMPT = "Could you please explain in detail how a car engine works?"
DEFAULT_PORT = 8000

# Logs (the logs/ folder is in .gitignore)
LOG_PATH = PROJECT_ROOT / "logs" / "gui_feedback.jsonl"
LOG_DB_PATH = PROJECT_ROOT / "logs" / "requests.db"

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
# Which length limits the Improve button offers: positions in nlp.simplifier.LENGTH_LIMITS, counted
# from 0. (0, 2) = the first and third limit, called limit1 and limit3 in notebook 08.
# Chosen from the live benchmark (notebook 08, WP7): limits 0 and 2 both save ~81% (measured).
# Limit 1 ("at most three sentences") saves less (74%), but the predictor over-rates it, so it
# would be ranked first while saving the least.
OFFERED_LIMITS = (0, 2)
# Offer the filler-stripped prompt on its own, without a length limit? Notebook 08 measured a
# median saving of 0% and a backfire rate of 48%, so no. (Stripped + a length limit is still offered.)
OFFER_STRIP_ONLY = False

# Web app: limits on what the API accepts, start-up and port
MAX_PROMPT_CHARS = 100_000
MAX_N_PARAMS = 1e13  # 10 trillion parameters: anything larger is a typo
MAX_LAYERS = 1000  # custom model layers (optional); real models have far fewer
WARMUP_PROMPT = "Could you please explain in detail how a car engine works?"
DEFAULT_PORT = 8000

# Logs (the logs/ folder is in .gitignore)
LOG_PATH = PROJECT_ROOT / "logs" / "gui_feedback.jsonl"
LOG_DB_PATH = PROJECT_ROOT / "logs" / "requests.db"

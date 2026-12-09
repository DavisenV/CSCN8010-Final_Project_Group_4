"""Shared constants for the WP5 tests."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# CHECK: use the same tokenizer that notebook 03 used to build features.csv.
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Parameter counts of the three measured models (FLOPs per token = 2 x parameters).
SMALL_MODEL = 0.5e9
LARGE_MODEL = 3e9

ENERGY_MODEL_DIR = ROOT / "model" / "energy_predictor"
ANOMALY_MODEL_FILE = ROOT / "model" / "anomaly_detector" / "anomaly_detector.joblib"

NORMAL_PROMPT = "What are the main causes of climate change?"
# CHECK: must be the exact concise suffix used in the dataset / recommender.
CONCISE_SUFFIX = " Answer in at most two sentences."

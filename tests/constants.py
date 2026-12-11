"""Shared constants for the WP5 tests."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# CHECK: use the same tokenizer that notebook 03 used to build features.csv.
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

# Exact parameter counts of the measured models (MODEL_PRESETS in src/nlp/parser.py).
SMALL_MODEL = 494_032_768      # Qwen2.5-0.5B
MEDIUM_MODEL = 1_543_714_304   # Qwen2.5-1.5B
LARGE_MODEL = 3_085_938_688    # Qwen2.5-3B
CUSTOM_MODEL = 7e9             # not a preset, so n_layers / hidden_size stay NaN

ENERGY_MODEL_DIR = ROOT / "model" / "energy_predictor"
ANOMALY_MODEL_FILE = ROOT / "model" / "anomaly_detector" / "anomaly_detector.joblib"

NORMAL_PROMPT = "What are the main causes of climate change?"
# The exact concise suffix measured in notebook 02 (= LENGTH_LIMITS[0] in src/nlp/simplifier.py).
CONCISE_SUFFIX = "\n\nPlease answer as briefly as possible, in one or two sentences."

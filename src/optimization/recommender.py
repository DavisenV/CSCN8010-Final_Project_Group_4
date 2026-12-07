"""
WP1 (part 2) - Recommender: the "Improve" button (Module 2).

    recommend("Explain how a car engine works.", n_params=1.5e9)
    -> [{"prompt": "...", "similarity": 0.93, "pred_energy_j": 61.2, "saving_pct": 78.4}, ...]
    -> []  when no rewrite is worth suggesting

  1. GATE      predicted answer of the original < MIN_ORIGINAL_TOKENS -> suggest nothing
  2. GENERATE  rule-based rewrites (src/nlp/simplifier.py)
  3. FILTER    keep rewrites whose meaning stays close (embedding similarity >= MIN_SIMILARITY)
  4. RANK      predicted energy with Module 1; keep those saving >= MIN_SAVING_PCT, lowest first
Thresholds are chosen in notebook 06.
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

from nlp.parser import build_request, load_tokenizer
from nlp.simplifier import generate_rewrites

# TODO (after WP4 is merged): take these from src/utils/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENERGY_MODEL_DIR = PROJECT_ROOT / "model" / "energy_predictor"
ANOMALY_MODEL_PATH = (
    PROJECT_ROOT / "model" / "anomaly_detector" / "anomaly_detector.joblib"
)

# Thresholds chosen in notebooks/training_notebooks/06_prompt_optimizer.ipynb
MIN_ORIGINAL_TOKENS = (
    100  # predicted answer of the original below this -> no suggestion
)
MIN_SIMILARITY = 0.85  # cosine similarity: original prompt vs. rewrite
MIN_SAVING_PCT = 20.0  # a rewrite must save at least this much predicted energy
MAX_SUGGESTIONS = 3


@lru_cache(maxsize=1)
def get_estimator():
    from prediction.estimator import EnergyEstimator

    return EnergyEstimator(ENERGY_MODEL_DIR)


@lru_cache(maxsize=1)
def get_detector():
    from anomaly.detector import AnomalyDetector

    return AnomalyDetector(ANOMALY_MODEL_PATH)


def predict_rows(prompts, n_params):
    """Feature rows + Module 1 prediction for several prompts on one model size, as one batch."""
    tokenizer = load_tokenizer()
    rows = pd.concat(
        [build_request(p, n_params, tokenizer) for p in prompts], ignore_index=True
    )
    return rows.join(get_estimator().predict(rows, rows["prompt"]))


def similarity(prompt, others):
    """Cosine similarity of `prompt` with each of `others` (all-MiniLM-L6-v2, the predictor's encoder)."""
    encoder = get_estimator().encoder
    vectors = encoder.encode(
        [prompt] + list(others), normalize_embeddings=True, show_progress_bar=False
    )
    return vectors[1:] @ vectors[0]


def estimate(prompt: str, n_params: float) -> dict:
    """Module 1 + anomaly check for one prompt: the real version of the UI's mock_estimate().

    Returns pred_output_tokens, j_per_token, pred_energy_j (+ mwh / kwh), is_anomaly,
    high_energy, model_extrapolated, reasons (list of sentences) and the feature row (for the logger).
    """
    row = predict_rows([prompt], n_params)
    check = get_detector().check(row).iloc[0]
    out = row.iloc[0]
    return {
        "pred_output_tokens": float(out["pred_output_tokens"]),
        "j_per_token": float(out["j_per_token"]),
        "pred_energy_j": float(out["pred_energy_j"]),
        "pred_energy_mwh": float(out["pred_energy_j"]) / 3.6,
        "pred_energy_kwh": float(out["pred_energy_j"]) / 3.6e6,
        "is_anomaly": bool(check["is_anomaly"]),
        "high_energy": bool(check["high_energy"]),
        "model_extrapolated": bool(check["model_extrapolated"]),
        "reasons": list(check["reasons"]),
        "features": row.drop(columns=["prompt"]).iloc[0].to_dict(),
    }


def recommend(prompt: str, n_params: float) -> list[dict]:
    """Lower-energy rewrites of `prompt`, best first. Empty list = no rewrite worth suggesting.

    Each dict: {"prompt": str, "similarity": float, "pred_energy_j": float, "saving_pct": float}
    """
    candidates = generate_rewrites(prompt)
    if not candidates:
        return []

    # One batch: row 0 is the original, the rest are the candidates
    rows = predict_rows([prompt] + candidates, n_params)
    original, rewrites = rows.iloc[0], rows.iloc[1:].copy()

    # 1. GATE: the original's answer is already short -> a rewrite is likely to backfire
    if original["pred_output_tokens"] < MIN_ORIGINAL_TOKENS:
        return []

    # 3. FILTER on meaning, 4. RANK on predicted energy
    rewrites["similarity"] = similarity(prompt, rewrites["prompt"])
    rewrites["saving_pct"] = 100 * (
        1 - rewrites["pred_energy_j"] / original["pred_energy_j"]
    )
    keep = rewrites[
        (rewrites["similarity"] >= MIN_SIMILARITY)
        & (rewrites["saving_pct"] >= MIN_SAVING_PCT)
    ]
    keep = keep.sort_values("pred_energy_j").head(MAX_SUGGESTIONS)

    return [
        {
            "prompt": r["prompt"],
            "similarity": round(float(r["similarity"]), 3),
            "pred_energy_j": round(float(r["pred_energy_j"]), 2),
            "saving_pct": round(float(r["saving_pct"]), 1),
        }
        for _, r in keep.iterrows()
    ]

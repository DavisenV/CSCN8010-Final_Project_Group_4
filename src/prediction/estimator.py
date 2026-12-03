"""
Energy prediction helpers shared by the training notebook (04) and the app.

Module 1 predicts the GPU energy of a prompt BEFORE it runs, in two stages:

    Stage 1  answer length:   predicted_output_tokens = length_model(prompt features)
    Stage 2  energy per token: joules_per_token = a * n_params ** b        (fitted on our measurements)

    predicted energy (J) = joules_per_token * predicted_output_tokens

Why two stages? Notebook 02 showed energy ~= (energy per token of the model) x (answer length),
with R^2 > 0.99 when the length is known. Stage 2 is a simple law in the model size, so it also
works for a model we never measured (it predicted the held-out 1.5B model within ~6%).

The SAME preprocessing must be used in training and in the app, so it lives here.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

# Count-like features have long tails (one prompt has 20x the words of another).
# log1p squeezes them, which helps the linear model and the neural network a lot.
LOG_FEATURES = [
    "n_chars", "n_words", "n_sentences", "n_paragraphs", "instruction_words", "context_words",
    "n_list_items_in_prompt", "requested_count", "word_limit", "sentence_limit",
    "input_tokens", "prompt_flops", "n_params", "flops_per_token", "hidden_size", "n_layers",
]


def prepare_features(df, columns):
    """Select `columns` from df (as floats) and apply log1p to the long-tailed ones."""
    X = df[columns].astype(float).copy()
    for col in columns:
        if col in LOG_FEATURES:
            X[col] = np.log1p(X[col])
    return X


def fit_energy_per_token_law(df):
    """Fit joules_per_token = a * n_params ** b, one point per model (log-log straight line).

    df needs the columns model, n_params, energy_j, output_tokens.
    Returns a dict {"a": ..., "b": ...}.
    """
    per_model = df.groupby("model").agg(
        n_params=("n_params", "first"), energy=("energy_j", "sum"), tokens=("output_tokens", "sum"))
    j_per_token = per_model["energy"] / per_model["tokens"]
    b, log_a = np.polyfit(np.log(per_model["n_params"]), np.log(j_per_token), 1)
    return {"a": float(np.exp(log_a)), "b": float(b)}


def joules_per_token(law, n_params):
    """Energy per output token (J) for a model with n_params parameters."""
    return law["a"] * np.asarray(n_params, dtype=float) ** law["b"]


def energy_from_tokens(law, n_params, output_tokens):
    """Stage 2: energy (J) = joules_per_token(model) x number of output tokens (at least 1)."""
    return joules_per_token(law, n_params) * np.maximum(np.asarray(output_tokens, dtype=float), 1.0)


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2))


def load_json(path):
    return json.loads(Path(path).read_text())

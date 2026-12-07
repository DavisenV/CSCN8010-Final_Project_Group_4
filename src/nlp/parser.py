"""
WP2 - Request builder: prompt + model settings -> the one-row feature table the models expect.

The energy predictor was trained on data/processed/features.csv (notebook 03). It only gives
sensible answers if the app computes every input column EXACTLY as in training.
This file is the single place that builds those columns, for the app, WP1, the tests and WP7.

"""

from functools import lru_cache
import pandas as pd
from nlp.complexity_score import extract_prompt_features
from prediction.estimator import count_input_tokens

# The three models we measured (exact values from data/raw/measurements_dolly_qwen.csv)
MODEL_PRESETS = {
    "Qwen2.5-0.5B": {"n_params": 494_032_768, "n_layers": 24, "hidden_size": 896},
    "Qwen2.5-1.5B": {"n_params": 1_543_714_304, "n_layers": 28, "hidden_size": 1536},
    "Qwen2.5-3B": {"n_params": 3_085_938_688, "n_layers": 36, "hidden_size": 2048},
}

# All Qwen2.5 sizes share one tokenizer, so the smallest one counts tokens for all of them
DEFAULT_TOKENIZER = "Qwen/Qwen2.5-0.5B-Instruct"

# The 6 model columns, in the same order as features.csv
MODEL_FEATURES = [
    "n_params",
    "n_layers",
    "hidden_size",
    "flops_per_token",
    "input_tokens",
    "prompt_flops",
]


@lru_cache(maxsize=2)
def load_tokenizer():
    """Load a hugging face tokenizer once and reuse it (Loading ~1 s, counting ~1 ms)"""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(DEFAULT_TOKENIZER)


def model_settings(
    preset=None, flops_per_token=None, n_params=None, n_layers=None, hidden_size=None
):
    """Turn what the user picked in the UI into the model columns.

    Give ONE of:
      preset          -> a name from MODEL_PRESETS (fills in everything)
      flops_per_token -> the protocol's FLOPs input; n_params = flops_per_token / 2
      n_params        -> the parameter count directly
    n_layers and hidden_size are optional for a custom model: neither the energy predictor nor the
    anomaly detector uses them, so they may stay unknown (NaN).
    """
    if preset is not None:
        settings = dict(MODEL_PRESETS[preset])
    elif flops_per_token is not None:
        settings = {
            "n_params": float(flops_per_token) / 2,
            "n_layers": n_layers,
            "hidden_size": hidden_size,
        }
    elif n_params is not None:
        settings = {
            "n_params": float(n_params),
            "n_layers": n_layers,
            "hidden_size": hidden_size,
        }
    else:
        raise ValueError("give a preset, flops_per_token or n_params")

    if settings["n_params"] <= 0:
        raise ValueError("the model must have more than 0 parameters")

    # A custom size that equals a measured model gets that model's real shape
    for p in MODEL_PRESETS.values():
        if settings["n_params"] == p["n_params"]:
            settings.update(n_layers=p["n_layers"], hidden_size=p["hidden_size"])

    settings["flops_per_token"] = 2 * settings["n_params"]
    return {k: (float("nan") if v is None else v) for k, v in settings.items()}


def build_request(
    prompt: str, n_params: float, tokenizer=None, n_layers=None, hidden_size=None
) -> pd.DataFrame:
    """One-row DataFrame with the 36 features of features.csv (same names and order) + the prompt.

    tokenizer: a Hugging Face tokenizer; None -> the shared Qwen2.5 tokenizer (load_tokenizer()).
    Usage:
        row = build_request(prompt, n_params)
        pred = est.predict(row, row["prompt"])        # Module 1
        det.check(row.join(pred))                     # anomaly detector needs pred_output_tokens
    """
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("the prompt is empty")
    if tokenizer is None:
        tokenizer = load_tokenizer()

    row = extract_prompt_features(prompt)  # 30 prompt features (a dict)
    model = model_settings(
        n_params=n_params, n_layers=n_layers, hidden_size=hidden_size
    )
    row["n_params"] = model["n_params"]
    row["n_layers"] = model["n_layers"]
    row["hidden_size"] = model["hidden_size"]
    row["flops_per_token"] = model["flops_per_token"]
    row["input_tokens"] = count_input_tokens(prompt, tokenizer)
    row["prompt_flops"] = row["flops_per_token"] * row["input_tokens"]
    row["prompt"] = prompt
    return pd.DataFrame([row])


def feature_columns():
    """The 36 feature names, in the order of features.csv (30 prompt features + 6 model features)."""
    return list(extract_prompt_features("x")) + MODEL_FEATURES

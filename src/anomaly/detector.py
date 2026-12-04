"""
Anomaly detection (protocol component 4): flag prompts with unusual, energy-hungry patterns.

An Isolation Forest is trained (notebook 05) on the "request profile" of normal prompts:
what the prompt looks like + how long the predictor expects the answer to be.
Prompts that are easy to isolate from the rest get flagged, with plain-language reasons
(which values are more extreme than almost all training prompts).

The same feature preparation is used in training and in the app, so it lives here.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# Features of a request, with a readable name for the explanations
ANOMALY_FEATURES = {
    "n_words": "prompt length (words)",
    "context_words": "pasted text (words)",
    "n_paragraphs": "paragraphs",
    "n_list_items_in_prompt": "items listed in the prompt",
    "requested_count": "number of items requested",
    "word_limit": "requested word count",
    "avg_sentence_len": "average sentence length (words)",
    "fk_grade": "reading grade level",
    "type_token_ratio": "vocabulary variety",
    "input_tokens": "input tokens",
    "pred_output_tokens": "predicted answer length (tokens)",
}
LOG_FEATURES = ["n_words", "context_words", "n_paragraphs", "n_list_items_in_prompt", "requested_count",
                "word_limit", "input_tokens", "pred_output_tokens"]
# Feature where an unusually LOW value is also worth mentioning (very repetitive text)
TWO_SIDED = ["type_token_ratio"]

EXTREME_PCT = 97.5      # a value above this training percentile counts as "extreme" in the explanation
HIGH_ENERGY_PCT = 95    # predicted answer length above this percentile -> "high energy"


def prepare_anomaly_features(df):
    X = df[list(ANOMALY_FEATURES)].astype(float).copy()
    for col in LOG_FEATURES:
        X[col] = np.log1p(X[col])
    return X


def share_below(train_values, value):
    """Share of training values (in %) that are lower than `value`."""
    return 100.0 * np.mean(np.asarray(train_values) < value)


def share_above(train_values, value):
    """Share of training values (in %) that are higher than `value`."""
    return 100.0 * np.mean(np.asarray(train_values) > value)


class AnomalyDetector:
    """Loads the bundle saved by notebook 05 and checks new requests.

    Two checks, both explained in plain language:
    1. Isolation Forest: is the combination of values unusual compared with normal prompts?
    2. Range check: is any value outside what the predictor saw in training?
       Then the energy estimate is an extrapolation and may be far off.
    """

    def __init__(self, bundle_or_path):
        if isinstance(bundle_or_path, (str, Path)):
            import joblib
            bundle_or_path = joblib.load(bundle_or_path)
        self.model = bundle_or_path["model"]
        self.scaler = bundle_or_path["scaler"]
        self.train_values = bundle_or_path["train_values"]       # {feature: np.array of training values}
        self.n_params_range = bundle_or_path["n_params_range"]   # (min, max) model size seen in training

    def check(self, features_df):
        """One row per request: is_anomaly, isolation_flag, out_of_range, anomaly_score (lower = more unusual),
        high_energy, model_extrapolated, reasons (list of sentences)."""
        X = self.scaler.transform(prepare_anomaly_features(features_df))
        scores = self.model.decision_function(X)
        iso_flags = self.model.predict(X) == -1
        out = []
        for (_, row), score, iso_flag in zip(features_df.iterrows(), scores, iso_flags):
            reasons, out_of_range = [], False
            for col, label in ANOMALY_FEATURES.items():
                values, value = self.train_values[col], row[col]
                if value > values.max():
                    out_of_range = True
                    reasons.append(f"{label} is {value:,.0f}: more than any normal prompt (max {values.max():,.0f})")
                elif share_below(values, value) >= EXTREME_PCT:
                    reasons.append(f"{label} is {value:,.0f}: higher than {share_below(values, value):.1f}% of normal prompts")
                elif col in TWO_SIDED and share_above(values, value) >= EXTREME_PCT:
                    reasons.append(f"{label} is {value:.2f}: lower than {share_above(values, value):.1f}% of normal prompts")
            high_energy = share_below(self.train_values["pred_output_tokens"],
                                      row["pred_output_tokens"]) >= HIGH_ENERGY_PCT
            lo, hi = self.n_params_range
            model_extrapolated = not lo <= row["n_params"] <= hi
            if model_extrapolated:
                reasons.append(f"model size {row['n_params'] / 1e9:.1f}B is outside the measured range "
                               f"({lo / 1e9:.1f}B to {hi / 1e9:.1f}B): energy per token comes from the fitted law")
            out.append({"is_anomaly": bool(iso_flag or out_of_range), "isolation_flag": bool(iso_flag),
                        "out_of_range": out_of_range, "anomaly_score": float(score),
                        "high_energy": bool(high_energy), "model_extrapolated": model_extrapolated,
                        "reasons": reasons})
        return pd.DataFrame(out, index=features_df.index)

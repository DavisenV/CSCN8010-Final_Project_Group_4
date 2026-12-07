"""WP2 tests: build_request() must rebuild features.csv exactly (the predictor's training data)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from nlp.parser import build_request, feature_columns, load_tokenizer, model_settings


def load_training_rows():
    """features.csv + the prompt text (stored only in the raw measurements)."""
    feat = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "features.csv")
    raw = pd.read_csv(
        PROJECT_ROOT / "data" / "raw" / "measurements_dolly_qwen.csv",
        usecols=["prompt_id", "variant", "model_name", "prompt"],
    )
    return feat.merge(
        raw,
        on=["prompt_id", "variant", "model_name"],
        how="left",
        validate="one_to_one",
    )


def test_columns_match_features_csv():
    feat_cols = pd.read_csv(
        PROJECT_ROOT / "data" / "processed" / "features.csv", nrows=0
    ).columns
    cols = feature_columns()
    assert len(cols) == 36
    assert cols == [c for c in feat_cols if c in cols], "same names, same order"


def test_reproduces_features_csv_for_20_prompts():
    df = load_training_rows()
    # 5 concise + 15 original prompts, all 3 model sizes mixed in
    sample = pd.concat(
        [
            df[df["variant"] == "concise"].sample(5, random_state=42),
            df[df["variant"] == "original"].sample(15, random_state=42),
        ]
    )
    tokenizer = load_tokenizer()
    mismatches = []
    for _, expected in sample.iterrows():
        built = build_request(expected["prompt"], expected["n_params"], tokenizer).iloc[
            0
        ]
        for col in feature_columns():
            if not np.isclose(float(built[col]), float(expected[col])):
                mismatches.append(
                    (expected["prompt_id"], col, built[col], expected[col])
                )
    assert not mismatches, f"{len(mismatches)} mismatches, first ones: {mismatches[:5]}"


def test_flops_input_maps_to_parameters():
    assert (
        model_settings(flops_per_token=14e9)["n_params"] == 7e9
    )  # FLOPs per token = 2 x parameters


def test_empty_prompt_is_refused():
    try:
        build_request("   ", 1e9)
    except ValueError:
        return
    raise AssertionError("an empty prompt must raise ValueError")


if __name__ == "__main__":  # run without pytest: uv run python tests/test_parser.py
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)

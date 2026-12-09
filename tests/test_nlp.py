"""Feature extraction: build_request (WP2) on known prompts."""
import pandas as pd
import pytest

import sys
from pathlib import Path

# Make `constants` (this folder) and `src` (repo root) importable however pytest is started.
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import (
    CONCISE_SUFFIX, CUSTOM_MODEL, LARGE_MODEL, MEDIUM_MODEL, NORMAL_PROMPT, ROOT, SMALL_MODEL,
)

FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"  # CHECK file name


def test_build_request_returns_one_row(build):
    row = build(NORMAL_PROMPT)
    assert isinstance(row, pd.DataFrame)
    assert len(row) == 1


def test_build_request_has_no_missing_values(build):
    row = build(NORMAL_PROMPT, SMALL_MODEL)  # a preset, so every column is known
    assert not row.isna().any().any(), row.columns[row.isna().any()].tolist()


def test_custom_model_only_leaves_shape_unknown(build):
    """For a non-preset size, only n_layers and hidden_size may be NaN (no model uses them)."""
    row = build(NORMAL_PROMPT, CUSTOM_MODEL)
    nan_cols = set(row.columns[row.isna().any()])
    assert nan_cols <= {"n_layers", "hidden_size"}, nan_cols


@pytest.mark.parametrize(
    "n_params, n_layers, hidden_size",
    [(SMALL_MODEL, 24, 896), (MEDIUM_MODEL, 28, 1536), (LARGE_MODEL, 36, 2048)],
)
def test_preset_size_fills_model_shape(build, n_params, n_layers, hidden_size):
    row = build(NORMAL_PROMPT, n_params).iloc[0]
    assert row["n_layers"] == n_layers
    assert row["hidden_size"] == hidden_size


def test_flops_are_twice_params(build):
    row = build(NORMAL_PROMPT, MEDIUM_MODEL).iloc[0]
    assert row["flops_per_token"] == 2 * row["n_params"]
    assert row["prompt_flops"] == row["flops_per_token"] * row["input_tokens"]


def test_columns_match_feature_columns(build):
    from nlp.parser import feature_columns

    assert list(build(NORMAL_PROMPT).columns) == feature_columns() + ["prompt"]


def test_empty_prompt_is_rejected(build):
    with pytest.raises(ValueError):
        build("   ")


def test_build_request_is_deterministic(build):
    pd.testing.assert_frame_equal(build(NORMAL_PROMPT), build(NORMAL_PROMPT))


def test_concise_suffix_gives_sentence_limit_2(build):
    row = build(NORMAL_PROMPT + CONCISE_SUFFIX)
    assert row["sentence_limit"].iloc[0] == 2


def test_plain_prompt_has_no_sentence_limit(build):
    row = build(NORMAL_PROMPT)
    assert row["sentence_limit"].iloc[0] != 2


def test_longer_prompt_has_more_tokens(build):
    short = build(NORMAL_PROMPT).iloc[0]
    long = build(NORMAL_PROMPT + " " + "Please explain each cause in detail. " * 20).iloc[0]
    assert long["input_tokens"] > short["input_tokens"]


def test_model_size_changes_only_model_features(build):
    small = build(NORMAL_PROMPT, SMALL_MODEL)
    large = build(NORMAL_PROMPT, LARGE_MODEL)
    assert list(small.columns) == list(large.columns)
    assert not small.equals(large), "n_params should change at least one feature"


@pytest.mark.skipif(not FEATURES_CSV.exists(), reason="features.csv not in repo")
def test_columns_match_training_features(build):
    training_cols = set(pd.read_csv(FEATURES_CSV, nrows=1).columns)
    non_feature_cols = {"prompt"}  # carried along for the estimator, not a feature
    missing = set(build(NORMAL_PROMPT).columns) - training_cols - non_feature_cols
    assert not missing, f"build_request makes columns not in features.csv: {missing}"

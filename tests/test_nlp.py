"""Feature extraction: build_request (WP2) on known prompts."""
import pandas as pd
import pytest

import sys
from pathlib import Path

# Make `constants` (this folder) and `src` (repo root) importable however pytest is started.
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import CONCISE_SUFFIX, LARGE_MODEL, NORMAL_PROMPT, ROOT, SMALL_MODEL

FEATURES_CSV = ROOT / "data" / "processed" / "features.csv"  # CHECK file name


def test_build_request_returns_one_row(build):
    row = build(NORMAL_PROMPT)
    assert isinstance(row, pd.DataFrame)
    assert len(row) == 1


def test_build_request_has_no_missing_values(build):
    row = build(NORMAL_PROMPT)
    assert not row.isna().any().any(), row.columns[row.isna().any()].tolist()


def test_build_request_is_deterministic(build):
    pd.testing.assert_frame_equal(build(NORMAL_PROMPT), build(NORMAL_PROMPT))


def test_concise_suffix_gives_sentence_limit_2(build):
    row = build(NORMAL_PROMPT + CONCISE_SUFFIX)
    assert row["sentence_limit"].iloc[0] == 2


def test_plain_prompt_has_no_sentence_limit(build):
    row = build(NORMAL_PROMPT)
    assert row["sentence_limit"].iloc[0] != 2


def test_longer_prompt_has_more_tokens(build):
    short = build(NORMAL_PROMPT)
    long = build(NORMAL_PROMPT + " " + "Please explain each cause in detail. " * 20)
    token_cols = [c for c in short.columns if "token" in c.lower()]
    # Prefer the prompt-length column (e.g. input_tokens / prompt_tokens) if there is one.
    prompt_cols = [c for c in token_cols if "input" in c.lower() or "prompt" in c.lower()]
    cols = prompt_cols or token_cols
    assert cols, f"no token-count feature found in {list(short.columns)}"
    assert (long[cols].iloc[0] > short[cols].iloc[0]).any(), cols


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

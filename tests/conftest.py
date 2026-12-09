"""Shared fixtures for the WP5 unit tests.

Everything expensive (tokenizer, saved models) is loaded once per test run.
Paths are built from the repo root, so `uv run pytest` works from any folder.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

# Make `constants` (this folder) and the src/ modules importable,
# whichever way pytest is started.
TESTS_DIR = Path(__file__).resolve().parent
ROOT = TESTS_DIR.parent
for _p in (str(TESTS_DIR), str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import (  # noqa: E402
    ANOMALY_MODEL_FILE, ENERGY_MODEL_DIR, SMALL_MODEL, TOKENIZER_NAME,
)


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_NAME)


@pytest.fixture(scope="session")
def estimator():
    from prediction.estimator import EnergyEstimator

    return EnergyEstimator(str(ENERGY_MODEL_DIR))


@pytest.fixture(scope="session")
def detector():
    from anomaly.detector import AnomalyDetector

    return AnomalyDetector(str(ANOMALY_MODEL_FILE))


@pytest.fixture(scope="session")
def build(tokenizer):
    """build(prompt, n_params) -> one-row feature table from WP2's parser."""
    from nlp.parser import build_request

    def _build(prompt: str, n_params: float = SMALL_MODEL) -> pd.DataFrame:
        return build_request(prompt, n_params, tokenizer)

    return _build


@pytest.fixture(scope="session")
def predict(build, estimator):
    """predict(prompt, n_params) -> (features, prediction) for one prompt."""

    def _predict(prompt: str, n_params: float = SMALL_MODEL):
        features = build(prompt, n_params)
        prediction = estimator.predict(features, [prompt])
        return features, prediction

    return _predict


@pytest.fixture(scope="session")
def check(predict, detector):
    """check(prompt, n_params) -> one-row anomaly result.

    The detector needs pred_output_tokens in the features, so the estimator
    runs first and its prediction is copied into the feature row.
    """

    def _check(prompt: str, n_params: float = SMALL_MODEL) -> pd.DataFrame:
        features, prediction = predict(prompt, n_params)
        features = features.copy()
        features["pred_output_tokens"] = prediction["pred_output_tokens"].to_numpy()
        return detector.check(features)

    return _check

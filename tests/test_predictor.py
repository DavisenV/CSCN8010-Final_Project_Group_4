"""Module 1: EnergyEstimator loads and gives sensible predictions."""
import sys
from pathlib import Path

# Make `constants` (this folder) and `src` (repo root) importable however pytest is started.
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import LARGE_MODEL, NORMAL_PROMPT, SMALL_MODEL

EXPECTED_COLUMNS = {"pred_output_tokens", "j_per_token", "pred_energy_j"}

SHORT_REQUEST = "What is the capital of France?"
LONG_REQUEST = (
    "Write a detailed essay of about 1000 words on the history of renewable energy, "
    "covering solar, wind and hydro power, with examples from several countries."
)


def test_estimator_loads(estimator):
    assert estimator is not None


def test_prediction_has_expected_columns(predict):
    _, pred = predict(NORMAL_PROMPT)
    assert EXPECTED_COLUMNS <= set(pred.columns)
    assert len(pred) == 1


def test_predictions_are_positive(predict):
    for prompt in (SHORT_REQUEST, NORMAL_PROMPT, LONG_REQUEST):
        _, pred = predict(prompt)
        assert (pred[list(EXPECTED_COLUMNS)] > 0).all().all(), prompt


def test_energy_is_tokens_times_joules_per_token(predict):
    _, pred = predict(NORMAL_PROMPT)
    row = pred.iloc[0]
    expected = row["pred_output_tokens"] * row["j_per_token"]
    # CHECK: loosen or drop if pred_energy_j also includes the prompt (prefill) cost.
    assert abs(row["pred_energy_j"] - expected) <= 0.05 * expected


def test_longer_request_gives_more_energy(predict):
    _, short = predict(SHORT_REQUEST)
    _, long = predict(LONG_REQUEST)
    assert long["pred_energy_j"].iloc[0] > short["pred_energy_j"].iloc[0]


def test_larger_model_gives_more_energy(predict):
    _, small = predict(NORMAL_PROMPT, SMALL_MODEL)
    _, large = predict(NORMAL_PROMPT, LARGE_MODEL)
    assert large["pred_energy_j"].iloc[0] > small["pred_energy_j"].iloc[0]

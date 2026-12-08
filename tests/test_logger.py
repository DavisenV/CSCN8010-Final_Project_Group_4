"""WP4 tests: the SQLite request log in src/utils/logger.py."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from utils import config, logger  # noqa: E402

SETTINGS = {"n_params": 1543714304}
ESTIMATE = {"pred_output_tokens": 357.07, "pred_energy_j": 924.68}
ANOMALY = {"is_anomaly": True, "reasons": ["Very long prompt."]}
SUGGESTION = {"prompt": "short", "saving_pct": 90.6}


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    path = tmp_path / "logs" / "requests.db"
    monkeypatch.setattr(config, "LOG_DB_PATH", path)
    return path


def test_empty_log_has_the_columns_and_creates_nothing(database):
    rows = logger.read_log()
    assert rows.empty and not database.exists()
    logger.log_request("hi", SETTINGS, ESTIMATE, ANOMALY, None, False)
    assert list(rows.columns) == list(logger.read_log().columns)


def test_write_then_read_back():
    logger.log_request("first", SETTINGS, ESTIMATE, ANOMALY, SUGGESTION, True)
    logger.log_request("second", SETTINGS, ESTIMATE, ANOMALY, None, False)
    rows = logger.read_log()
    assert list(rows["prompt"]) == ["first", "second"]
    row = rows.iloc[0]
    assert row["time"].endswith("+00:00")
    assert row["pred_output_tokens"] == 357.07 and row["pred_energy_j"] == 924.68
    assert row["is_anomaly"] == 1 and row["accepted"] == 1
    assert json.loads(row["settings"]) == SETTINGS
    assert json.loads(row["anomaly_reasons"]) == ["Very long prompt."]
    assert json.loads(row["suggestion"]) == SUGGESTION


def test_no_suggestion_is_stored_as_null():
    logger.log_request("hi", SETTINGS, ESTIMATE, ANOMALY, None, False)
    assert logger.read_log().iloc[0]["suggestion"] is None


def test_prompt_is_stored_exactly():
    prompt = 'He said "hi"\nit\'s fine; DROP TABLE requests; -- café ⚡'
    logger.log_request(prompt, SETTINGS, ESTIMATE, ANOMALY, None, False)
    assert logger.read_log().iloc[0]["prompt"] == prompt

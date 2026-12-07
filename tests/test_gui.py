"""WP3 tests: the Flask server in src/gui/app.py (pages, API contract, input checks)."""

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "gui"))
import app as gui  # noqa: E402

N_1_5B = 1543714304
ENGINE = "Could you please explain in detail how a car engine works?"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(gui, "LOG_PATH", tmp_path / "logs" / "gui_feedback.jsonl")
    return gui.app.test_client()


# ---------- pages and input checks (fast: no models) ----------


def test_pages_and_static_files_are_served(client):
    for url in ["/", "/gallery", "/static/css/style.css", "/static/js/app.js",
                "/static/js/mock.js", "/static/fonts/inter-variable.woff2"]:
        assert client.get(url).status_code == 200, url


@pytest.mark.parametrize("body", [
    {"prompt": "", "n_params": N_1_5B},
    {"prompt": "   ", "n_params": N_1_5B},
    {"prompt": 42, "n_params": N_1_5B},
    {"prompt": "hi"},
    {"prompt": "hi", "n_params": True},
    {"prompt": "hi", "n_params": "1e9"},
    {"prompt": "hi", "n_params": -1},
    {"prompt": "hi", "n_params": 0},
    {"prompt": "hi", "n_params": 1e14},
    {"prompt": "x" * 100_001, "n_params": N_1_5B},
    ["not", "an", "object"],
])
def test_bad_input_gets_400_with_a_message(client, body):
    for route in ["/api/estimate", "/api/recommend"]:
        response = client.post(route, json=body)
        assert response.status_code == 400
        assert response.get_json()["error"]


def test_api_errors_are_json(client):
    assert client.get("/api/missing").get_json()["error"]
    assert client.get("/api/estimate").status_code == 405


def test_log_appends_one_json_line(client):
    record = {"prompt": ENGINE, "settings": {"n_params": N_1_5B}, "estimate": {"pred_energy_j": 924.7},
              "suggestion": {"prompt": "short", "pred_energy_j": 87.2}, "accepted": True}
    assert client.post("/api/log", json=record).get_json() == {"ok": True}
    assert client.post("/api/log", json=record).get_json() == {"ok": True}
    lines = gui.LOG_PATH.read_text().splitlines()
    assert len(lines) == 2
    saved = json.loads(lines[0])
    assert saved["prompt"] == ENGINE and saved["accepted"] is True and "time" in saved


# ---------- estimate and recommend (slow: loads the models) ----------


def test_estimate_returns_the_fields_the_page_reads(client):
    data = client.post("/api/estimate", json={"prompt": ENGINE, "n_params": N_1_5B}).get_json()
    assert "features" not in data
    for key in ["pred_output_tokens", "j_per_token", "pred_energy_j", "pred_energy_mwh",
                "pred_energy_kwh", "is_anomaly", "high_energy", "model_extrapolated", "reasons"]:
        assert key in data, key
    assert data["pred_energy_j"] == pytest.approx(data["pred_output_tokens"] * data["j_per_token"])


def test_recommend_matches_the_recommender(client):
    data = client.post("/api/recommend", json={"prompt": ENGINE, "n_params": N_1_5B}).get_json()
    assert data["suggestions"] == gui.recommender.recommend(ENGINE, N_1_5B)
    assert 1 <= len(data["suggestions"]) <= 3


def test_mock_fixtures_match_the_live_api(client):
    # mock.js replays recorded outputs; they must still agree with the models.
    mock = (PROJECT_ROOT / "src" / "gui" / "static" / "js" / "mock.js").read_text()
    live = client.post("/api/estimate", json={"prompt": ENGINE, "n_params": N_1_5B}).get_json()
    assert f'"pred_energy_j": {round(live["pred_energy_j"], 2)}' in mock
    for s in client.post("/api/recommend", json={"prompt": ENGINE, "n_params": N_1_5B}).get_json()["suggestions"]:
        assert f',{s["pred_energy_j"]},{s["saving_pct"]},{s["similarity"]}]' in mock

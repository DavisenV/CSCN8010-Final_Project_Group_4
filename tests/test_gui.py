"""Flask app (WP3, src/gui/app.py): routes, input checks and logging.

Uses Flask's test client, so no server is started. The models load once per
test run (on the first /api/estimate or /api/recommend call). Logging is
redirected to a temp folder, so the tests never write into the repo's logs/.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP_FILE = ROOT / "src" / "gui" / "app.py"
N_PARAMS = 1543714304  # Qwen2.5-1.5B, the app's own default

# CHECK: keys that recommender.estimate() returns to the GUI.
ESTIMATE_KEYS = {"pred_output_tokens", "pred_energy_j", "is_anomaly", "reasons"}
SUGGESTION_KEYS = {"prompt", "similarity", "pred_energy_j", "saving_pct"}

pytestmark = pytest.mark.skipif(not APP_FILE.exists(), reason="src/gui/app.py not found")


@pytest.fixture(scope="session")
def gui():
    """Import app.py once, by file path (it puts src/ on sys.path itself)."""
    spec = importlib.util.spec_from_file_location("sustainable_ai_gui_app", APP_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.app.config["TESTING"] = True
    return module


@pytest.fixture
def db_calls(gui, monkeypatch, tmp_path):
    """Send logs to tmp_path and record log_request calls instead of using SQLite."""
    calls = []
    monkeypatch.setattr(gui, "LOG_PATH", tmp_path / "gui_feedback.jsonl")
    monkeypatch.setattr(gui, "log_request", lambda *args: calls.append(args))
    return calls


@pytest.fixture
def client(gui, db_calls):
    return gui.app.test_client()


def post(client, path, prompt="What are the main causes of climate change?", n_params=N_PARAMS):
    return client.post(path, json={"prompt": prompt, "n_params": n_params})


def long_paste(n_words=3000):
    words = "energy model data center prompt answer token power grid carbon cooling".split()
    return "Summarise this text: " + " ".join(words[i % len(words)] for i in range(n_words))


# --- pages and health --------------------------------------------------------

def test_index_page(client):
    assert client.get("/").status_code == 200


def test_gallery_page(client):
    assert client.get("/gallery").status_code == 200


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.get_json()["ok"] is True
    assert "models_ready" in resp.get_json()


def test_unknown_api_route_returns_json_404(client):
    resp = client.get("/api/does-not-exist")
    assert resp.status_code == 404
    assert "error" in resp.get_json()


# --- input checks (400s; no model needed) -----------------------------------

@pytest.mark.parametrize("path", ["/api/estimate", "/api/recommend"])
def test_body_not_json_is_400(client, path):
    resp = client.post(path, data="not json", content_type="application/json")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


@pytest.mark.parametrize("path", ["/api/estimate", "/api/recommend"])
def test_json_not_object_is_400(client, path):
    assert client.post(path, json=["a", "list"]).status_code == 400


@pytest.mark.parametrize("prompt", ["", "   ", None, 42])
def test_empty_or_bad_prompt_is_400(client, prompt):
    assert post(client, "/api/estimate", prompt=prompt).status_code == 400


def test_too_long_prompt_is_400(client, gui):
    assert post(client, "/api/estimate", prompt="a" * (gui.MAX_PROMPT_CHARS + 1)).status_code == 400


@pytest.mark.parametrize("n_params", ["1.5B", None, True, 0, -1, float("inf")])
def test_bad_n_params_is_400(client, n_params):
    body = json.dumps({"prompt": "Hello", "n_params": n_params}, allow_nan=True)
    resp = client.post("/api/estimate", data=body, content_type="application/json")
    assert resp.status_code == 400


def test_n_params_above_max_is_400(client, gui):
    assert post(client, "/api/estimate", n_params=gui.MAX_N_PARAMS * 10).status_code == 400


@pytest.mark.parametrize("n_layers", ["28", True, 0, -1, 2.5, 1001, float("nan")])
def test_bad_n_layers_is_400(client, n_layers):
    body = json.dumps({"prompt": "Hello", "n_params": 7e9, "n_layers": n_layers}, allow_nan=True)
    for path in ("/api/estimate", "/api/recommend"):
        resp = client.post(path, data=body, content_type="application/json")
        assert resp.status_code == 400, path
        assert "n_layers" in resp.get_json()["error"]


@pytest.mark.parametrize("n_layers, saved", [(None, None), (28, 28), (28.0, 28)])
def test_n_layers_is_optional_and_logged(client, db_calls, n_layers, saved):
    body = {"prompt": "Name three renewable energy sources.", "n_params": 7e9, "n_layers": n_layers}
    assert client.post("/api/estimate", json=body).status_code == 200
    assert db_calls[0][1] == {"n_params": 7e9, "n_layers": saved}


def test_n_layers_does_not_change_the_estimate(client):
    # The trained models predict from n_params only; layers are recorded, not used.
    prompt = "Name three renewable energy sources."
    without = client.post("/api/estimate", json={"prompt": prompt, "n_params": 7e9}).get_json()
    with_layers = client.post("/api/estimate", json={"prompt": prompt, "n_params": 7e9, "n_layers": 80}).get_json()
    assert with_layers["pred_energy_j"] == without["pred_energy_j"]


def test_bad_input_is_not_logged(client, db_calls):
    post(client, "/api/estimate", prompt="")
    assert db_calls == []


# --- estimate and recommend (real models) -----------------------------------

def test_estimate_returns_expected_keys(client):
    resp = post(client, "/api/estimate")
    assert resp.status_code == 200, resp.get_json()
    data = resp.get_json()
    assert ESTIMATE_KEYS <= set(data), set(data)
    assert "features" not in data
    assert data["pred_energy_j"] > 0
    assert data["is_anomaly"] is False


def test_estimate_is_logged_once(client, db_calls):
    prompt = "Name three renewable energy sources."
    post(client, "/api/estimate", prompt=prompt)
    assert len(db_calls) == 1
    assert db_calls[0][0] == prompt


def test_3000_word_paste_is_flagged(client, gui):
    paste = long_paste()
    if len(paste) > gui.MAX_PROMPT_CHARS:
        pytest.skip("a 3,000-word paste is over MAX_PROMPT_CHARS")
    data = post(client, "/api/estimate", prompt=paste).get_json()
    assert data["is_anomaly"] is True
    assert data["reasons"], "a flagged prompt should explain why"


def test_recommend_returns_suggestions(client):
    resp = post(client, "/api/recommend", prompt="Explain in detail how solar panels work.")
    assert resp.status_code == 200, resp.get_json()
    suggestions = resp.get_json()["suggestions"]
    assert isinstance(suggestions, list)  # an empty list is allowed
    for s in suggestions:
        assert SUGGESTION_KEYS <= set(s), set(s)


# --- /api/log ---------------------------------------------------------------

def test_log_writes_one_line(client, gui, db_calls):
    body = {"prompt": "hi", "settings": {"n_params": N_PARAMS}, "estimate": None,
            "suggestion": None, "accepted": True}
    resp = client.post("/api/log", json=body)
    assert resp.status_code == 200 and resp.get_json() == {"ok": True}
    lines = gui.LOG_PATH.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["prompt"] == "hi" and record["accepted"] is True
    assert len(db_calls) == 1


@pytest.mark.parametrize("body", [{"settings": {}}, {"prompt": "hi", "settings": "x"}])
def test_log_bad_body_is_400(client, body):
    assert client.post("/api/log", json=body).status_code == 400

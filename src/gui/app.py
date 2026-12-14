"""Flask server for the Sustainable AI prompt optimizer (WP3).

Serves the single-page GUI in templates/ and static/, and a small JSON API
backed by src/optimization/recommender.py:

    POST /api/estimate   {prompt, n_params}  -> energy estimate and anomaly flags
    POST /api/recommend  {prompt, n_params}  -> {"suggestions": [...]}
    POST /api/log        {prompt, settings, estimate, suggestion, accepted} -> {"ok": true}
    GET  /api/health                         -> {"ok": true, "models_ready": bool}
    GET  /gallery                            -> WP8 screenshot gallery

Logs, both in logs/ (paths in src/utils/config.py). Both store the prompts users
type, as plain text:

    requests.db          SQLite: every estimate and every accepted rewrite
    gui_feedback.jsonl   file: what is sent to /api/log

Run from the repository root:

    uv run python src/gui/app.py            # http://127.0.0.1:8000
    PORT=8080 uv run python src/gui/app.py
"""

from __future__ import annotations

import json
import logging
import math
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

GUI_DIR = Path(__file__).resolve().parent
SRC_DIR = GUI_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from optimization import recommender  # noqa: E402  (needs SRC_DIR on sys.path)
from utils.config import (  # noqa: E402
    DEFAULT_PORT,
    LOG_PATH,
    MAX_LAYERS,
    MAX_N_PARAMS,
    MAX_PROMPT_CHARS,
    WARMUP_PROMPT,
)
from utils.logger import log_request  # noqa: E402

log = logging.getLogger("sustainable_ai.gui")

app = Flask(
    __name__,
    template_folder=str(GUI_DIR / "templates"),
    static_folder=str(GUI_DIR / "static"),
    static_url_path="/static",
)
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024  # 2 MB request bodies
app.json.sort_keys = False

# The models are loaded once and shared. One lock serialises model calls, so the
# warm-up thread and the first request never load the same model twice.
_model_lock = threading.Lock()
_models_ready = threading.Event()
_log_lock = threading.Lock()


class BadRequest(ValueError):
    """Input the client must fix. Returned as HTTP 400 with the message."""


def _read_prompt_request() -> tuple[str, float, int | None]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise BadRequest("Send a JSON object with 'prompt' and 'n_params'.")

    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise BadRequest("'prompt' must be non-empty text.")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise BadRequest(f"'prompt' is longer than {MAX_PROMPT_CHARS:,} characters.")

    n_params = body.get("n_params")
    if isinstance(n_params, bool) or not isinstance(n_params, (int, float)):
        raise BadRequest("'n_params' must be a number.")
    if not math.isfinite(n_params) or n_params <= 0 or n_params > MAX_N_PARAMS:
        raise BadRequest("'n_params' must be a positive number of parameters.")

    # Optional: the protocol asks for the number of layers. The trained models predict from
    # n_params only, so it is recorded with the request but does not change the estimate.
    n_layers = body.get("n_layers")
    if n_layers is not None:
        if (
            isinstance(n_layers, bool)
            or not isinstance(n_layers, (int, float))
            or not math.isfinite(n_layers)
            or n_layers != int(n_layers)
            or not 1 <= n_layers <= MAX_LAYERS
        ):
            raise BadRequest(f"'n_layers' must be a whole number from 1 to {MAX_LAYERS:,}.")
        n_layers = int(n_layers)

    return prompt.strip(), n_params, n_layers


def _plain(value):
    """Convert numpy scalars and containers to JSON-safe Python values."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _log_to_db(prompt, settings, estimate, suggestion, accepted) -> None:
    """Add one row to the database. A failure is logged and never reaches the client."""
    flags = ("is_anomaly", "high_energy", "model_extrapolated", "reasons")
    anomaly = {k: estimate[k] for k in flags if estimate and k in estimate}
    try:
        log_request(prompt, settings, estimate, anomaly, suggestion, accepted)
    except Exception:
        log.exception("Could not write to the request database.")


def _warm_up() -> None:
    try:
        with _model_lock:
            recommender.recommend(WARMUP_PROMPT, 1543714304)
        log.info("Models loaded.")
    except Exception:  # the first real request will report the error
        log.exception("Model warm-up failed.")
    finally:
        _models_ready.set()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/gallery")
def gallery():
    return render_template("gallery.html")


@app.get("/api/health")
def health():
    return jsonify(ok=True, models_ready=_models_ready.is_set())


@app.post("/api/estimate")
def api_estimate():
    prompt, n_params, n_layers = _read_prompt_request()
    with _model_lock:
        result = recommender.estimate(prompt, n_params)
    _models_ready.set()
    result.pop("features", None)  # model inputs: large and not used by the GUI
    result = _plain(result)
    _log_to_db(prompt, {"n_params": n_params, "n_layers": n_layers}, result, None, False)
    return jsonify(result)


@app.post("/api/recommend")
def api_recommend():
    prompt, n_params, _ = _read_prompt_request()
    with _model_lock:
        suggestions = recommender.recommend(prompt, n_params)
    _models_ready.set()
    return jsonify(suggestions=_plain(suggestions))


@app.post("/api/log")
def api_log():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("prompt"), str):
        raise BadRequest("Send a JSON object with at least 'prompt'.")
    for key in ("settings", "estimate", "suggestion"):
        if not isinstance(body.get(key), (dict, type(None))):
            raise BadRequest(f"'{key}' must be a JSON object.")
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt": body["prompt"][:MAX_PROMPT_CHARS],
        "settings": body.get("settings"),
        "estimate": body.get("estimate"),
        "suggestion": body.get("suggestion"),
        "accepted": bool(body.get("accepted")),
    }
    with _log_lock:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _log_to_db(
        record["prompt"],
        record["settings"],
        record["estimate"],
        record["suggestion"],
        record["accepted"],
    )
    return jsonify(ok=True)


@app.errorhandler(BadRequest)
def bad_request(err: BadRequest):
    return jsonify(error=str(err)), 400


@app.errorhandler(HTTPException)
def http_error(err: HTTPException):
    if request.path.startswith("/api/"):
        return jsonify(error=err.description), err.code
    return err


@app.errorhandler(Exception)
def server_error(err: Exception):
    log.exception("Unhandled error on %s", request.path)
    return jsonify(error="The estimate service failed. See the server log."), 500


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    threading.Thread(target=_warm_up, name="warm-up", daemon=True).start()
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    log.info("Sustainable AI GUI on http://127.0.0.1:%d", port)
    app.run(host="127.0.0.1", port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()

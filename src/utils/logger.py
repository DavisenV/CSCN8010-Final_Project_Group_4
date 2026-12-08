"""
WP4 - Request log in SQLite (config.LOG_DB_PATH).

    log_request(prompt, settings, estimate, anomaly, suggestion, accepted)
    read_log()  -> DataFrame, one row per logged request, oldest first

The prompt is stored as plain text.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

from utils import config

_COLUMNS = {
    "id": "INTEGER PRIMARY KEY",
    "time": "TEXT",  # UTC, ISO format
    "prompt": "TEXT",
    "settings": "TEXT",  # JSON
    "pred_output_tokens": "REAL",
    "pred_energy_j": "REAL",
    "is_anomaly": "INTEGER",
    "anomaly_reasons": "TEXT",  # JSON list
    "suggestion": "TEXT",  # JSON, or NULL
    "accepted": "INTEGER",  # 0 or 1
}


def log_request(
    prompt,
    settings: dict,
    estimate: dict,
    anomaly: dict,
    suggestion: dict | None,
    accepted: bool,
):
    """Add one row. The database and its table are created on first use."""
    settings, estimate, anomaly = settings or {}, estimate or {}, anomaly or {}
    is_anomaly = anomaly.get("is_anomaly")
    row = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt": prompt,
        "settings": json.dumps(settings, ensure_ascii=False),
        "pred_output_tokens": estimate.get("pred_output_tokens"),
        "pred_energy_j": estimate.get("pred_energy_j"),
        "is_anomaly": None if is_anomaly is None else int(bool(is_anomaly)),
        "anomaly_reasons": json.dumps(anomaly.get("reasons") or [], ensure_ascii=False),
        "suggestion": None
        if suggestion is None
        else json.dumps(suggestion, ensure_ascii=False),
        "accepted": int(bool(accepted)),
    }
    table = ", ".join(f"{name} {kind}" for name, kind in _COLUMNS.items())

    config.LOG_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    # `with db` commits; closing() is what closes the connection
    with closing(sqlite3.connect(config.LOG_DB_PATH)) as db, db:
        db.execute(f"CREATE TABLE IF NOT EXISTS requests ({table})")
        db.execute(
            f"INSERT INTO requests ({', '.join(row)}) "
            f"VALUES ({', '.join('?' * len(row))})",
            list(row.values()),
        )


def read_log() -> pd.DataFrame:
    """The whole log. Empty, with the same columns, when there is no database yet."""
    if not config.LOG_DB_PATH.exists():
        return pd.DataFrame(columns=list(_COLUMNS))
    with closing(sqlite3.connect(config.LOG_DB_PATH)) as db:
        return pd.read_sql_query("SELECT * FROM requests ORDER BY id", db)

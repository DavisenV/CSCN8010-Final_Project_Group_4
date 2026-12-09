"""Anomaly detector: normal prompts pass, huge pastes are flagged."""
import random

import sys
from pathlib import Path

# Make `constants` (this folder) and `src` (repo root) importable however pytest is started.
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent), str(_HERE.parent / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from constants import NORMAL_PROMPT

EXPECTED_COLUMNS = {
    "is_anomaly", "isolation_flag", "out_of_range", "anomaly_score",
    "high_energy", "model_extrapolated", "reasons",
}

_WORDS = (
    "energy model data center prompt answer token power grid carbon water cooling "
    "server rack network storage memory compute training inference latency budget"
).split()


def make_paste(n_words: int = 3000, seed: int = 0) -> str:
    rng = random.Random(seed)
    words = [rng.choice(_WORDS) for _ in range(n_words)]
    sentences = [" ".join(words[i:i + 15]).capitalize() + "." for i in range(0, n_words, 15)]
    return "Summarise this text: " + " ".join(sentences)


def test_result_has_expected_columns(check):
    result = check(NORMAL_PROMPT)
    assert EXPECTED_COLUMNS <= set(result.columns)
    assert len(result) == 1


def test_normal_prompt_not_flagged(check):
    result = check(NORMAL_PROMPT).iloc[0]
    assert not bool(result["is_anomaly"]), result["reasons"]


def test_3000_word_paste_flagged(check):
    paste = make_paste(3000)
    assert len(paste.split()) >= 3000
    result = check(paste).iloc[0]
    assert bool(result["is_anomaly"])


def test_flagged_prompt_has_reasons(check):
    reasons = check(make_paste(3000)).iloc[0]["reasons"]
    assert isinstance(reasons, list) and len(reasons) > 0
    assert all(isinstance(r, str) and r for r in reasons)

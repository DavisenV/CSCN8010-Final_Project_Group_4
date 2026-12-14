"""WP1 tests: the rewriter's rules and the recommend() contract from the work plan."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from nlp.complexity_score import extract_prompt_features
from nlp.simplifier import (
    LENGTH_LIMITS,
    add_length_limit,
    generate_rewrites,
    strip_filler,
)
from optimization import recommender
from optimization.recommender import estimate, recommend

PASTE = "Who founded the company?\n\nThe company was founded in 1998 in Paris by Marie Dubois and two friends."


# ---------- simplifier (fast: no models) ----------


def test_length_limit_is_seen_by_the_predictor_features():
    # as its own paragraph the limit counts as instruction -> cue_short and sentence_limit are set
    features = extract_prompt_features(add_length_limit(PASTE, LENGTH_LIMITS[0]))
    assert features["cue_short"] == 1 and features["sentence_limit"] == 2


def test_strip_filler_removes_filler_and_verbose_requests():
    assert (
        strip_filler(
            "Hi! Could you please explain in detail how a car engine works? Thanks!"
        )
        == "Explain how a car engine works?"
    )
    assert (
        strip_filler("Write a detailed essay about Rome.")
        == "Write an essay about Rome."
    )


def test_strip_filler_leaves_real_questions_alone():
    for prompt in [
        "What can you do with a broken umbrella?",
        "How long does it take to boil an egg?",
        "Please?",
    ]:
        assert strip_filler(prompt) == prompt


def test_generate_rewrites_counts_and_never_returns_the_original():
    assert (
        len(
            generate_rewrites(
                "Could you please explain in detail how a car engine works?"
            )
        )
        == 7
    )
    rewrites = generate_rewrites("Who wrote Hamlet?")
    assert len(rewrites) == 3 and "Who wrote Hamlet?" not in rewrites


# ---------- recommender (loads the saved models: a few seconds) ----------


def test_recommend_matches_the_shared_interface():
    out = recommend("Explain how a car engine works.", 1_543_714_304)
    assert isinstance(out, list) and 1 <= len(out) <= recommender.MAX_SUGGESTIONS
    for s in out:
        assert set(s) == {"prompt", "similarity", "pred_energy_j", "saving_pct"}
        assert isinstance(s["prompt"], str)
        assert all(
            isinstance(s[k], float)
            for k in ("similarity", "pred_energy_j", "saving_pct")
        )


def test_suggestions_save_energy_keep_meaning_and_are_ranked():
    out = recommend(
        "Write a short story about a robot who learns to paint.", 3_085_938_688
    )
    assert all(s["saving_pct"] >= recommender.MIN_SAVING_PCT for s in out)
    assert all(s["similarity"] >= recommender.MIN_SIMILARITY for s in out)
    energies = [s["pred_energy_j"] for s in out]
    assert energies == sorted(energies), "lowest energy first"


def test_every_suggestion_ends_with_an_offered_length_limit():
    # notebook 08 (WP7): only the limits in config.OFFERED_LIMITS are offered, and the stripped
    # prompt alone (no limit) is not, because it saved nothing when measured
    offered = [LENGTH_LIMITS[i] for i in recommender.OFFERED_LIMITS]
    out = recommend("Could you please explain in detail how a car engine works?", 1_543_714_304)
    assert out
    for s in out:
        last = s["prompt"].splitlines()[-1]
        assert last in offered, f"suggestion without an offered length limit: {last!r}"


def test_settings_can_be_overridden_for_experiments():
    prompt = "Could you please explain in detail how a car engine works?"
    out = recommend(prompt, 1_543_714_304, limits=LENGTH_LIMITS[:1], strip_only=False)
    assert out
    assert all(s["prompt"].endswith(LENGTH_LIMITS[0]) for s in out)


def test_gate_stays_silent_when_the_answer_is_already_short():
    assert (
        recommend(
            "Extract the year from this text.\n\nThe company was founded in 1998.",
            1_543_714_304,
        )
        == []
    )


def test_estimate_flags_a_huge_paste_but_not_a_normal_prompt():
    assert not estimate("Explain how a car engine works.", 1_543_714_304)["is_anomaly"]
    huge = (
        "The quick brown fox jumps over the lazy dog. " * 400
    ) + "\n\nSummarize the text above."
    result = estimate(huge, 1_543_714_304)
    assert result["is_anomaly"] and result["reasons"]


if (
    __name__ == "__main__"
):  # run without pytest: uv run python tests/test_recommender.py
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed:", name)

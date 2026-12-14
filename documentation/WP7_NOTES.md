# WP7 changes: live benchmark (notebook 08)

## What the benchmark found
- **Module 1 on unseen prompts** is less accurate than notebook 04's test set suggested. On Dolly prompts as
  written, R²(log) is 0.27 vs 0.52 and the typical error is 48% vs 39%.
- **The measured length limit holds up:** it saves a median 81% on new prompts (notebook 02: 80%).
- **"Answer briefly, in at most three sentences."** saves the least (74%). Module 1 predicts it saves the most
  (83%), so with all limits on, the Improve button showed it first and the top suggestion got worse.
- **"Answer in one sentence."** saves as much as the measured limit (81%).
- **The stripped prompt on its own** saves nothing (median 0.3%, backfires 48% of the time). Stripped *plus* a
  length limit is the best rewrite (about 89%).
- **Anomaly detector:** flags 4 of 5 stress prompts. It misses "write a complete to-do app with tests".

## Code changes
- `src/utils/config.py`: `USE_UNMEASURED_LIMITS` is replaced by `OFFERED_LIMITS = (0, 2)` (first and third
  limit) and `OFFER_STRIP_ONLY = False`.
- `src/nlp/simplifier.py`: `MEASURED_LIMITS` removed (all limits are measured now). Comments updated.
- `src/optimization/recommender.py`: `recommend()` uses the two new settings. It also takes optional
  `limits=` / `strip_only=` arguments, which notebook 08 uses to compare settings (the app never passes them).
- `src/gui/static/js/mock.js`: offline demo re-recorded with the new recommender. Its fallback now uses the
  measured limit.
- `tests/test_recommender.py`: the old "only the measured limit" test is replaced by two tests (every
  suggestion ends with an offered limit; the settings can be overridden). 71 tests pass.

## Notebooks and reports
- `notebooks/experiments/08_live_benchmark.ipynb`: new decision rule B (end-to-end replay, added after the
  first run and labelled as such), a replay of 5 settings, and a like-for-like comparison with notebook 04.
  `TEST_MODE = False`; re-running it re-uses all measurements and only redoes the analysis.
- `notebooks/training_notebooks/06_prompt_optimizer.ipynb`: WP7 note added, re-run.
- `notebooks/simulation/07_workload_simulation.ipynb`: re-run (the Improve savings come from `recommend()`).
- `reports/evaluation.md`: WP6 and WP7 sections regenerated, Module 2 bullet updated.
- `reports/energy_estimates.csv`, `reports/simulation_results.csv`, `reports/visualizations/07_*.png` and `08_*.png`.
- `.gitignore`: ignores `*_TEST.csv` / `*_TEST.png`.

## Still to do (WP8)
- The app screenshots in `documentation/images/gui/` show the old suggestions ("at most three sentences"
  on top). Retake them for the user manual.

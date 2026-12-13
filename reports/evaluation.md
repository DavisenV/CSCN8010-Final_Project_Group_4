# Evaluation

Results of the trained models. Numbers come from the notebooks' outputs (seed 42, RTX 3070 measurements).

## Module 1: energy predictor (notebook 04)

**Task:** predict the GPU energy of a prompt *before* it runs.
**Data:** 1,311 measurements (437 prompts × 3 Qwen2.5 models), split by prompt into train 900 / validation 210 / test 201 rows.
**Choice of model:** on the validation set. The test set was used once, for the final model.

### Validation set

| Model | R² (log energy) | Typical error (MdAPE) | Within 2× |
|---|---|---|---|
| Baseline: median per model | 0.15 | 69% | 33% |
| Baseline: linear regression on protocol inputs (layers, FLOPs/token, input tokens) | 0.22 | 69% | 39% |
| Linear regression (Ridge), 36 features | 0.59 | 45% | 72% |
| Random Forest, 36 features | 0.58 | 46% | 65% |
| MLP (PyTorch), 36 features | 0.61 | 44% | 72% |
| Two-stage: MLP length × energy-per-token law | 0.59 | 44% | 70% |
| **Two-stage: MLP length (+ sentence embeddings) × law (final)** | **0.66** | **38%** | **74%** |
| Two-stage with the *true* length (ceiling, not usable) | 0.998 | 3% | 100% |

### Test set (final model, used once)

| Model | R² (log energy) | MAE | Typical error (MdAPE) | Within 2× |
|---|---|---|---|---|
| **Final: two-stage MLP + embeddings** | **0.64** | **175 J** | **38%** | **73%** |
| Baseline: linear regression (protocol inputs) | 0.21 | 314 J | 67% | 40% |
| Baseline: median per model | 0.11 | 333 J | 69% | 37% |

### Energy-per-token law (stage 2)

J per output token = 7.6·10⁻⁷ × N^0.71 (N = parameters; RTX 3070). Fitted on two models, it predicted the third (1.5B, never seen) within **5.5%** (2.54 vs 2.69 J/token).

### Unseen model test (train on 0.5B + 3B, evaluate on 1.5B)

| Model | R² (log energy) | MdAPE |
|---|---|---|
| Direct linear regression | 0.36 | 49% |
| Two-stage (Ridge length × law) | 0.34 | 50% |
| Direct Random Forest | 0.22 | 49% |

The energy-per-token part transfers well; the answer-length part does not (each LLM has its own talkativeness).

### Concise prompts (input for Module 2)

On the 57 original/concise pairs in the test set, the predictor says the concise version uses less energy in 100% of pairs (measured: 89%); predicted median saving 83% vs measured 80%. It cannot detect the cases where the concise version backfires.

### Saved files (`model/energy_predictor/`)

`length_mlp.pt`, `length_preprocessing.joblib`, `energy_per_token_law.json`, `length_rf.joblib` (backup), `metadata.json`. Figures in `reports/visualizations/`; all scores in `reports/energy_predictor_results.csv`.

## Anomaly detection (notebook 05)

**Method:** Isolation Forest (contamination 2%, 300 trees) on an 11-feature request profile (prompt features + predicted answer length), plus a rule that flags any value above the training maximum (the energy predictor would be extrapolating). Every flag comes with plain-language reasons. Code: `src/anomaly/detector.py`.

**No labels exist**, so the flags were checked against things the detector did not see, on the 411 unseen val + test rows:

| | Rows | Hit the 512-token cap | Energy vs. model median | Prediction error (MdAPE) |
|---|---|---|---|---|
| Normal | 389 | 5% | 0.65× | 38% |
| Flagged by Isolation Forest | 22 | 23% | 1.02× | 53% |

- One-Class SVM with the same setting flagged 12.4% of new prompts (Isolation Forest: 5.4%), so it was not used.
- With the range check, 8.0% of new requests are flagged.
- **Stress test:** 4/4 made-up anomalies flagged (huge pasted text, 100 items, 2,000-word essay, 60 topics); 0/3 normal prompts flagged.
- **Weakness found in the energy predictor:** requests beyond the training range get far too short predictions (2,000-word essay → ~18 tokens). The range check warns about these.

Saved: `model/anomaly_detector/anomaly_detector.joblib`, `metadata.json`.

## Module 2: the Improve button (notebook 06)

**Method:** rule-based rewrites (`src/nlp/simplifier.py`): strip filler and "in detail" requests, and add a length limit. Then `src/optimization/recommender.py` runs four steps:
1. **Gate:** stay silent if the original's predicted answer is under 100 tokens.
2. **Filter:** keep rewrites whose prompt meaning stays close (cosine similarity ≥ 0.85).
3. **Rank:** order them by predicted energy.
4. **Threshold:** keep those that save at least 20%.

**Measured pairs:** 117 prompts × 3 models = 351 original/concise pairs.

| Result | Value |
|---|---|
| Median measured saving | 80% (81% of total energy) |
| Pairs where the concise prompt used more energy (no gate) | 40 (11.4%) |
| Original vs. concise answer similarity (median cosine) | 0.82; 5% below 0.5 |
| With the gate at 100 predicted tokens: prompts that get a suggestion | 80% |
| With the gate: backfire rate | 3.9% (test split only: 6.1%, n = 49) |
| With the gate: share of the possible saving kept | 98% |

- **Backfire happens when the original answer is already short:** the backfire rate is 75% for original answers of 30 tokens or fewer and 0% from 100 to 200 tokens. Many low-similarity pairs are refusals of the original prompt, where the concise version got a real answer.
- **Similarity threshold 0.85:** set just below the lowest prompt similarity of a measured concise rewrite (0.865).
- **Only the measured length limit is offered for now** (`USE_UNMEASURED_LIMITS = False` in `src/utils/config.py`). The two other limits are predictor extrapolations until WP7 measures them.
- **Limitation:** answer similarity measures topic overlap, not correctness or completeness.

Figures: `visualizations/module2_answer_similarity.png`, `visualizations/module2_backfire_gate.png`.

<!-- WP6:start -->
## Data-center workload simulation (WP6)

We simulated one day of traffic for a data center: 1,000,000 prompts drawn from the
320 unique Dolly prompts in our dataset, served by a model mix of
Qwen2.5-0.5B 50%, Qwen2.5-1.5B 30%, Qwen2.5-3B 20%. The energy of each prompt comes from the Module 1 predictor (`EnergyEstimator`),
run once per unique prompt and model and then sampled up to the full day. Improve savings
come from WP1 recommend(); a suggestion exists for 79% of prompt/model pairs. Grid intensity:
Ontario 74 g/kWh, Coal-heavy 820 g/kWh. Electricity price: 0.142 CAD/kWh. PUE: 1.0.

| Improve adoption | Energy (kWh/day) | Saving | CO₂ Ontario (kg) | CO₂ Coal-heavy (kg) | Cost (CAD/day) |
|---:|---:|---:|---:|---:|---:|
| 0% | 124.6 | 0.0% | 9.2 | 102.1 | 17.69 |
| 25% | 100.7 | 19.2% | 7.5 | 82.6 | 14.30 |
| 50% | 76.8 | 38.3% | 5.7 | 63.0 | 10.91 |
| 100% | 29.4 | 76.4% | 2.2 | 24.1 | 4.18 |

Without Improve the day uses 124.6 kWh (448 J per
prompt). If every user accepted the suggestion, this falls to 29.4 kWh, a
76% saving, or about 34.7 MWh
per year. The same workload emits about 11x more CO₂ on the
Coal-heavy grid than on the Ontario grid.

![Daily energy per scenario](visualizations/07_simulation_energy.png)

![Daily CO2 per scenario](visualizations/07_simulation_co2.png)

**Limitations.** Energy is GPU energy measured on one RTX 3070 (PUE 1.0 adds no cooling or
idle power); a production data center with batching on server GPUs would use less per prompt.
The predictor's typical error is about 38% per prompt, which largely averages out over a
million prompts but any systematic bias does not. Prompts are drawn uniformly from Dolly,
and the model mix and adoption rates are assumptions, not observed behaviour.

**Model mix sensitivity (kWh per day).**

| mix | kWh, no Improve | kWh, 100% Improve |
|---|---:|---:|
| Default mix | 124.6 | 29.4 |
| All Qwen2.5-0.5B | 60.6 | 16.4 |
| All Qwen2.5-1.5B | 145.1 | 34.2 |
| All Qwen2.5-3B | 253.2 | 54.7 |
<!-- WP6:end -->

<!-- WP7:start -->
## Live benchmark (WP7, notebook 08)

We measured **70 new prompts** that are not in the training data (8 new Dolly
prompts per category and 6 hand-written verbose prompts), plus 5 stress
prompts, on 3 Qwen2.5 models on NVIDIA GeForce RTX 3070: 996 measurements in total, each prompt as written and
in every rewrite the Improve button can produce. Method as in notebook 02 (NVML energy counter, greedy
decoding, `MAX_NEW_TOKENS = 512`, each measurement at least 2 s).

### Module 1 on unseen prompts

|  | n | R² (log) | MdAPE % | within 2× % |
|---|---:|---:|---:|---:|
| new prompts, as written | 210 | 0.32 | 48 | 62 |
| new prompts, rewrites | 714 | 0.41 | 39 | 74 |
| new prompts, all | 924 | 0.54 | 41 | 72 |
| stress prompts | 72 | -2.35 | 96 | 18 |

On new prompts as written: R²(log) 0.32, MdAPE 48%, 62% within 2×
(notebook 04 held-out test: 0.64, 38%, 73%). Over all variants: R²(log) 0.54.

![Predicted vs measured](visualizations/08_live_predicted_vs_measured.png)

### Measured saving of each rewrite

| variant | pairs | median saving % | total saving % | backfire % | backfire after gate % | predicted median saving % | answer similarity |
|---|---:|---:|---:|---:|---:|---:|---:|
| limit1 | 210 | 81.4 | 84.0 | 8.6 | 7.2 | 79.0 | 0.81 |
| limit2 | 210 | 74.0 | 75.6 | 14.8 | 11.0 | 82.6 | 0.82 |
| limit3 | 210 | 81.0 | 84.2 | 10.0 | 8.8 | 73.9 | 0.80 |
| stripped | 21 | 0.3 | 9.7 | 47.6 | 47.6 | 1.1 | 0.86 |
| stripped+limit1 | 21 | 89.1 | 88.4 | 0.0 | 0.0 | 82.1 | 0.79 |
| stripped+limit2 | 21 | 84.5 | 83.8 | 0.0 | 0.0 | 84.5 | 0.79 |
| stripped+limit3 | 21 | 88.0 | 87.8 | 0.0 | 0.0 | 77.1 | 0.77 |

![Rewrite savings](visualizations/08_live_rewrite_savings.png)

### The Improve button, replayed on measured data

| setting | prompts_x_models | suggestion_pct | top_median_measured_saving_pct | top_median_pred_saving_pct | top_backfire_pct | top_is_cheapest_pct | no_suggestion_but_could_save_20pct |
|---|---:|---:|---:|---:|---:|---:|---:|
| all limits | 210 | 86.2 | 78.9 | 83.2 | 8.8 | 16.0 | 20 |
| measured limit only | 210 | 81.9 | 84.2 | 80.8 | 7.6 | 96.5 | 25 |

### Stress prompts

The detector agreed with the expected flag in
80% of stress prompt × model rows, and
flagged 1.4% of the normal new prompts as anomalies.

### Decision

`limit2`: PASS (OK median saving 74% >= 20%; OK backfire 11.0% <= 7.2% + 5; OK answer similarity 0.82 >= 0.81 - 0.05)<br>`limit3`: PASS (OK median saving 81% >= 20%; OK backfire 8.8% <= 7.2% + 5; OK answer similarity 0.80 >= 0.81 - 0.05)

**Recommendation: `USE_UNMEASURED_LIMITS = True`.** Raw data: `data/raw/benchmark_live.csv`;
predicted vs measured per row: `reports/energy_estimates.csv`.
<!-- WP7:end -->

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

<!-- WP6:start -->
## Data-center workload simulation (WP6)

We simulated one day of traffic for a data center: 1,000,000 prompts drawn from the
437 unique Dolly prompts in our dataset, served by a model mix of
Qwen2.5-0.5B 50%, Qwen2.5-1.5B 30%, Qwen2.5-3B 20%. The energy of each prompt comes from the Module 1 predictor (`EnergyEstimator`),
run once per unique prompt and model and then sampled up to the full day. Improve savings
come from WP1 recommend(); a suggestion exists for 59% of prompt/model pairs. Grid intensity:
Ontario 74 g/kWh, Coal-heavy 820 g/kWh. Electricity price: 0.142 CAD/kWh. PUE: 1.0.

| Improve adoption | Energy (kWh/day) | Saving | CO₂ Ontario (kg) | CO₂ Coal-heavy (kg) | Cost (CAD/day) |
|---:|---:|---:|---:|---:|---:|
| 0% | 97.8 | 0.0% | 7.2 | 80.2 | 13.89 |
| 25% | 81.3 | 16.9% | 6.0 | 66.6 | 11.54 |
| 50% | 64.8 | 33.7% | 4.8 | 53.1 | 9.20 |
| 100% | 32.0 | 67.2% | 2.4 | 26.3 | 4.55 |

Without Improve the day uses 97.8 kWh (352 J per
prompt). If every user accepted the suggestion, this falls to 32.0 kWh, a
67% saving, or about 24.0 MWh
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
| Default mix | 97.8 | 32.0 |
| All Qwen2.5-0.5B | 48.1 | 17.2 |
| All Qwen2.5-1.5B | 114.0 | 38.6 |
| All Qwen2.5-3B | 197.6 | 59.3 |
<!-- WP6:end -->

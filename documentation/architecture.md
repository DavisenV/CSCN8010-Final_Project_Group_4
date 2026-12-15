# Architecture

How the parts of the Sustainable AI project fit together: what runs when a user submits a prompt,
how the models behind it were built, and why the design differs from the protocol's suggestion where
it does. For how to *use* the app, see [`user_manual.md`](user_manual.md); for the results, see
[`reports/evaluation.md`](../reports/evaluation.md).

## 1. Overview

The project has two halves:

- **Offline (notebooks).** We measured the real GPU energy of 1,311 prompts on three Qwen2.5 models,
  turned the prompts into features, and trained the models: an energy predictor, an anomaly detector
  and the thresholds of the prompt recommender. Their output is a set of files in `model/` and a few
  settings in `src/utils/config.py`.
- **Online (the app).** A Flask web app loads those files once and answers each prompt in well under
  a second. It never runs a language model: it *predicts* the energy from the prompt text and the model
  size.

The one rule that ties the halves together: **the app computes every model input with the same code
that produced the training data** (`src/nlp/`). A feature computed differently at run time would make
every prediction silently wrong.

---

## 2. What happens when a user submits a prompt

```mermaid
flowchart TD
    UI["Browser: index.html + app.js<br/>prompt, model size"] -->|"POST /api/estimate"| APP["Flask app<br/>src/gui/app.py"]
    UI -->|"POST /api/recommend<br/>(Improve button)"| APP
    APP --> REC["recommender.py<br/>estimate() / recommend()"]

    subgraph NLP ["NLP module (src/nlp)"]
        PARSER["parser.py<br/>build_request()"]
        CX["complexity_score.py<br/>30 prompt features"]
        TOK["Qwen2.5 tokenizer<br/>input tokens"]
        SIMP["simplifier.py<br/>rule-based rewrites"]
    end

    REC --> PARSER
    PARSER --> CX
    PARSER --> TOK
    REC -->|"Improve only"| SIMP

    PARSER -->|"one row: 36 features"| EST["EnergyEstimator<br/>src/prediction/estimator.py"]
    EST -->|"stage 1: MLP + sentence embeddings"| LEN["predicted answer length (tokens)"]
    EST -->|"stage 2: a · N^b"| JPT["energy per token (J)"]
    LEN --> E["predicted energy = tokens × J/token"]
    JPT --> E
    E --> DET["AnomalyDetector<br/>src/anomaly/detector.py"]
    DET --> OUT["JSON: energy, warnings + reasons,<br/>up to 3 suggestions"]
    OUT --> UI
    APP --> LOG[("logs/requests.db<br/>SQLite")]

    MODELS[["model/energy_predictor/<br/>model/anomaly_detector/"]] -.->|"loaded once at start-up"| EST
    MODELS -.-> DET
```

### An estimate (`/api/estimate`), step by step

1. **Browser.** The user picks a model size (a Qwen2.5 preset, or FLOPs per token for a custom model)
   and types a prompt. `app.js` sends `{prompt, n_params, n_layers}` to the server (`n_layers` is
   optional for a custom model and is only recorded).
2. **Request building** (`nlp/parser.py`, `build_request`). One row with the 36 features of the
   training table, in the same order:
   - **30 prompt features** from `nlp/complexity_score.py`: length (words, sentences, paragraphs,
     pasted context), readability (Flesch, grade level), vocabulary variety, question type, task cues
     (list, explain, creative, summarize, extract, …), and explicit requests ("list 10 …", "in 50 words",
     "in two sentences");
   - **6 model features**: parameters, layers, hidden size, FLOPs per token, **input tokens** (counted
     with the real Qwen2.5 tokenizer and chat template, as in the measurements), prompt FLOPs.
3. **Energy prediction** (`prediction/estimator.py`, `EnergyEstimator`), in two stages:
   - **Stage 1, answer length.** A PyTorch MLP (48 inputs → 128 → 64 → 1) predicts
     log(1 + output tokens) from 32 of the features plus a 16-dimension PCA summary of the prompt's
     sentence embedding (`all-MiniLM-L6-v2`). The embedding captures *what kind of task* the prompt is,
     which the hand-made features miss.
   - **Stage 2, energy per token.** A power law fitted to the measurements:
     J per output token = 7.62·10⁻⁷ × N^0.711 (N = parameters, RTX 3070). It gives any model size an
     energy per token, including sizes we never measured.
   - **Energy = predicted tokens × J per token**, in joules (the page converts to mWh or kWh).
4. **Anomaly check** (`anomaly/detector.py`, `AnomalyDetector.check`). Three outputs with
   plain-language reasons:
   - an Isolation Forest flags an **unusual combination** of 11 request values (prompt shape plus the
     predicted answer length);
   - a range check flags any value **above the training maximum**, because the predictor would be
     extrapolating;
   - **high energy** when the predicted answer is longer than 95% of training prompts, and **model
     extrapolated** when the size is outside the measured 0.5B to 3.1B.
5. **Logging** (`utils/logger.py`). One row in `logs/requests.db`.
6. **Response.** JSON with the energy, its two factors, the flags and the reasons. The page draws the
   meter, the breakdown and any warning.

### An Improve request (`/api/recommend`)

`recommender.recommend()` runs four steps:

1. **Generate** candidates (`nlp/simplifier.py`): strip filler and "be long" requests ("Could you
   please", "in detail"), and append a length limit. Which limits are offered is set by
   `OFFERED_LIMITS` in `config.py`; the stripped prompt alone is not offered (`OFFER_STRIP_ONLY`).
2. **Gate.** If the original's predicted answer is under 100 tokens, return nothing: measured short
   answers often get *longer* when a limit is added.
3. **Filter on meaning.** Keep candidates whose prompt embedding has cosine similarity ≥ 0.85 with the
   original.
4. **Rank on predicted energy.** Predict all candidates in one batch, keep those that save at least
   20%, and return the best three.

When the user clicks **Use this prompt**, the page logs the accepted suggestion (`/api/log`) and
estimates the new prompt.

### Timing

On a 4-core laptop CPU (no GPU needed for the app): loading the models takes about 7–10 s, done in a
background thread at start-up; then an estimate takes about **50 ms** and an Improve request about
**50 ms**.

---

## 3. How the protocol's components map to the project

| # | Protocol component | Our implementation | Where |
|---|---|---|---|
| 1 | **User interface** (Streamlit/Flask; prompt, layers, training time, FLOPs; energy in kWh; suggested prompt) | Flask server + one HTML/CSS/JS page with a JSON API. Inputs: prompt, model preset or FLOPs per token and layers, training time. Output in J, mWh or kWh, plus suggestions and warnings. A demo mode replays recorded results when no server is running. | `src/gui/` |
| 2 | **NLP module** (parse, complexity, simplify; embeddings, similarity, T5/GPT-2 simplifier) | Parser, 30 linguistic features, real tokenizer counts, sentence embeddings for prediction and similarity. The simplifier is **rule-based** (see 5.2). | `src/nlp/` |
| 3 | **Energy prediction** (linear regression, Random Forest, small NN) | All three were compared in notebook 04. Final: a **two-stage** model, MLP for answer length × power law for energy per token. | `src/prediction/estimator.py`, `model/energy_predictor/` |
| 4 | **Anomaly detection** (Isolation Forest / One-Class SVM, explainable) | Isolation Forest (One-Class SVM compared and rejected) + a training-range check, with reasons for every flag. | `src/anomaly/detector.py`, `model/anomaly_detector/` |
| 5 | **Optimization and recommendation** (similarity search, LLM variants, rank by predicted energy) | Candidate rewrites → gate → embedding similarity → ranking by Module 1's predicted energy. | `src/optimization/recommender.py` |
| 6 | **Logging and reporting** (SQLite/PostgreSQL; prompt, parameters, estimate, chosen recommendation) | SQLite with exactly those fields, plus the anomaly reasons. Reports in `reports/`. | `src/utils/logger.py`, `logs/`, `reports/` |
| 7 | **Offline training** (models saved as `.pt`/`.pkl`) | Notebooks 01–08, with 03–07 run as a DVC pipeline (`dvc.yaml`, 4.1); PyTorch (`.pt`) and scikit-learn (`.joblib`) files, loaded by the app. | `notebooks/`, `model/` |

---

## 4. The offline pipeline

```mermaid
flowchart TD
    D["Dolly 15k prompts"] --> N02["02 · measure energy<br/>3 Qwen2.5 models, RTX 3070"]
    N01["01 · measurement pilot<br/>method + accuracy"] -.-> N02
    N02 -->|"data/raw/measurements_dolly_qwen.csv<br/>1,311 rows"| N03["03 · features"]
    N03 -->|"data/processed/features.csv"| N04["04 · energy predictor"]
    N04 -->|"model/energy_predictor/"| N05["05 · anomaly detector"]
    N05 -->|"model/anomaly_detector/"| N06["06 · prompt optimizer<br/>thresholds"]
    N04 --> N06
    N06 -->|"config.py thresholds"| N07["07 · data-center simulation"]
    N06 --> N08["08 · live benchmark<br/>996 new measurements"]
    N08 -->|"OFFERED_LIMITS,<br/>OFFER_STRIP_ONLY"| CFG["src/utils/config.py"]
    N07 --> R["reports/evaluation.md"]
    N08 --> R
```

| Notebook | Does | Writes |
|---|---|---|
| `experiments/01_energy_measurement_pilot` | Tests the measurement method on GPT-2: NVML energy counter vs power sampling vs CodeCarbon; finds that a measurement must last ≥ 2 s | `data/raw/pilot_gpt2_measurements.csv` |
| `experiments/02_energy_data_collection` | Measures 320 Dolly prompts (+117 concise versions) on Qwen2.5 0.5B/1.5B/3B | `data/raw/measurements_dolly_qwen.csv`, `dolly_prompt_sample.csv` |
| `experiments/03_feature_engineering` | Computes the 36 features with `src/nlp/`; splits by prompt into train/validation/test | `data/processed/features.csv`, `feature_dictionary.csv` |
| `training_notebooks/04_energy_predictor` | Baselines, linear, Random Forest, MLP, two-stage; final model chosen on validation, tested once | `model/energy_predictor/`, `reports/energy_predictor_results.csv` |
| `training_notebooks/05_anomaly_detection` | Isolation Forest vs One-Class SVM, range check, stress test | `model/anomaly_detector/` |
| `training_notebooks/06_prompt_optimizer` | Measured savings of the concise rewrite; chooses the gate (100 tokens), similarity (0.85) and saving (20%) thresholds | thresholds in `config.py` |
| `simulation/07_workload_simulation` | One day of 1,000,000 prompts in a data center, with 0–100% use of Improve | `reports/simulation_results.csv`, WP6 section |
| `experiments/08_live_benchmark` | Measures 75 new prompts in every rewrite; checks both modules and the detector on unseen data; decides which rewrites to offer | `data/raw/benchmark_live.csv`, `reports/energy_estimates.csv`, WP7 section |

### 4.1 DVC pipeline

Notebooks 03 to 07 are a DVC pipeline (`dvc.yaml`). Each stage runs one notebook with papermill
from the notebook's own folder, and DVC re-runs only the stages whose inputs (data, notebook or
`src/` code) changed.

```bash
uv run dvc pull
```

```bash
uv run dvc repro
```

```mermaid
flowchart TD
    RAW["data/raw/measurements_dolly_qwen.csv<br/>dvc add (from notebooks 01–02, GPU)"] --> F["features · 03"]
    F --> E["train_energy_predictor · 04"]
    F --> A["train_anomaly · 05"]
    E --> A
    F --> O["prompt_optimizer · 06"]
    E --> O
    F --> S["simulate · 07<br/>params.yaml"]
    E --> S
```

| Stage | Notebook | Outputs |
|---|---|---|
| `features` | 03 | `data/processed/features.csv`, `feature_dictionary.csv` |
| `train_energy_predictor` | 04 | `model/energy_predictor/`, `reports/energy_predictor_results.csv`, 3 charts |
| `train_anomaly` | 05 | `model/anomaly_detector/` |
| `prompt_optimizer` | 06 | 2 charts; also checks the thresholds in `config.py` and the `recommend()` contract |
| `simulate` | 07 | `reports/simulation_results.csv`, 2 charts, the prediction cache |

- **Input:** the raw measurements are tracked with `dvc add`. The file itself is kept in the DVC
  store `dvc_remote/`, a folder in the repository, so `dvc pull` works without an account.
- **Not stages:** notebooks 01, 02 and 08 need an NVIDIA GPU, so they are run by hand.
- **Outputs stay in Git** (`cache: false`): DVC records their hashes in `dvc.lock`, and the app
  still runs from a plain `git clone`.
- **Parameters:** `params.yaml` holds the simulation settings (requests per day, PUE, seed). DVC
  passes them to notebook 07 with papermill (its config cell is tagged `parameters` by
  `scripts/tag_parameters.py`). `uv run dvc params diff` shows what changed since the last commit.
- **Prediction cache:** notebook 07 caches its predictions in
  `data/processed/simulation_unique_predictions.csv`. As a stage output, DVC deletes it before each
  run, so a retrained model is never simulated with old predictions.
- `reports/evaluation.md` is rewritten by notebooks 07 and 08, so it is not a DVC output.

---

## 5. Design decisions

### 5.1 We measured our own energy data
No public dataset pairs prompts with measured inference energy for several model sizes. We measured it
with the GPU's built-in energy counter (NVML), each measurement repeated until it lasts at least 2 s
(the counter updates every 100 ms), with greedy decoding so a prompt always gets the same answer.

### 5.2 Rule-based rewrites instead of a T5/GPT-2 simplifier
The protocol suggests a fine-tuned language model to rewrite prompts. Our measurements showed why a
rewrite saves energy: an output token costs 65–100× an input token, so **only a shorter answer saves
energy**. Making the prompt itself shorter barely matters (stripping filler alone saved 0.3%, WP7),
while a length limit saved about 81%. Rules can add that limit reliably. A rewriting model would cost
energy itself, could change the meaning, and would need training data we do not have. The parts of the
protocol's design that matter here are kept: embeddings for similarity, and ranking by predicted energy.

### 5.3 A two-stage predictor
Energy is almost exactly *answer tokens × energy per token* (correlation 0.998 to 1.000 within each model, notebook 02). So the
predictor is split along that line: the hard, prompt-dependent part (how long will the answer be?) is
learned; the model-dependent part (joules per token) is a power law of the parameter count. This makes
the result explainable on screen, and lets the app price model sizes we never measured. Of the
protocol's inputs, **FLOPs per token** enters as the parameter count (FLOPs ≈ 2 × parameters);
**layers** add nothing once the parameter count is known (the app records them with each request); **training time** is shown for the record but
does not affect the energy of answering one prompt.

### 5.4 One place builds the features
`nlp/parser.py` is the only code that turns a prompt into model inputs, for the notebooks, the app,
the tests and the benchmark. Notebook 03 and the app therefore cannot drift apart; `tests/test_parser.py`
checks that the app's features match `features.csv` exactly.

### 5.5 Settings come from measurements
Every threshold in `src/utils/config.py` cites the notebook that chose it: the gate, the similarity and
saving thresholds (notebook 06), and which length limits are offered (notebook 08, after the live
benchmark showed that the predictor over-rates one of them).

### 5.6 Flask and a plain web page instead of Streamlit
A JSON API keeps the models testable without a browser (`tests/test_gui.py`), the page can show a
custom meter and a word-level diff of each rewrite, and the page still works without the server in demo
mode (for presentations). The page has no build step and no external downloads.

### 5.7 Models load once, lazily
Loading the predictor, detector, tokenizer and embedding model takes several seconds, so they are
loaded once per process (cached with `lru_cache`) in a background thread when the app starts. A
request that arrives earlier waits for them; the page shows "Loading models…".

---

## 6. Data and model files

| File | Made by | Used by |
|---|---|---|
| `data/raw/measurements_dolly_qwen.csv` | notebook 02 (tracked by DVC: `.csv.dvc` pointer, file in `dvc_remote/`) | 03–07 |
| `data/processed/features.csv` | notebook 03 | 04, 05, 06, 08 |
| `model/energy_predictor/length_mlp.pt` | notebook 04 | app (stage 1 weights) |
| `model/energy_predictor/length_preprocessing.joblib` | notebook 04 | app (feature list, log transform, PCA, scaler) |
| `model/energy_predictor/energy_per_token_law.json` | notebook 04 | app (stage 2: a, b) |
| `model/energy_predictor/length_rf.joblib` | notebook 04 | backup Random Forest, not used by the app |
| `model/anomaly_detector/anomaly_detector.joblib` | notebook 05 | app (Isolation Forest, scaler, training values for the reasons) |
| `data/raw/benchmark_live.csv` | notebook 08 | notebook 08 |
| `dvc.yaml`, `params.yaml`, `dvc.lock` | the team / `dvc repro` | DVC: the stages, simulation settings, and the hashes of every input and output |
| `reports/energy_estimates.csv` | notebook 08 | report (predicted vs measured, per measurement) |
| `logs/requests.db`, `logs/gui_feedback.jsonl` | app | the team (not in Git: contains typed prompts) |

The sentence-embedding model (`all-MiniLM-L6-v2`) and the Qwen2.5 tokenizer are downloaded from
Hugging Face on first use and cached.

---

## 7. Source layout

```
src/
├── gui/            app.py (Flask: page, gallery, /api/*), templates/, static/ (CSS, JS, fonts)
├── nlp/            parser.py, complexity_score.py, simplifier.py
├── prediction/     estimator.py (EnergyEstimator, power law, MLP definition)
├── anomaly/        detector.py (AnomalyDetector)
├── optimization/   recommender.py (estimate(), recommend())
├── simulation/     workload.py (notebook 07's helpers)
└── utils/          config.py (paths and thresholds), logger.py (SQLite log)
```

Differences from the protocol's suggested layout: there is no `gui/layout.py` (the layout is in
`templates/index.html`); there is no `model/nlp_transformer/` or `model/prompt_optimizer/` because no
transformer is fine-tuned (5.2); there is no `data/synthetic/` (all data is measured); `src/simulation/`,
`src/utils/`, `notebooks/simulation/`, `scripts/` and the DVC files were added.

---

## 8. Tests

`uv run pytest` runs 82 tests in about 10 seconds:

| File | Checks |
|---|---|
| `test_nlp.py` | the request row: complete, deterministic, right columns; presets vs custom sizes; length limits detected |
| `test_parser.py` | rebuilds `features.csv` exactly for 20 prompts; FLOPs per token → parameters |
| `test_predictor.py` | the saved model loads; energy = tokens × J/token; longer requests and larger models cost more |
| `test_anomaly.py` | a normal prompt passes; a 3,000-word paste is flagged, with reasons |
| `test_recommender.py` | rewrite rules; only offered limits; the gate; suggestions save energy, keep meaning and are ranked |
| `test_gui.py` | pages and health check; input validation (400 errors); estimate, recommend and log routes; logging |
| `test_logger.py` | the SQLite log: write and read back, empty log, missing suggestion |

---

## 9. Limits and how to extend

- **One GPU.** Energy per token was measured on an RTX 3070. For other hardware, re-run notebook 02 on
  it (a few hours) and notebooks 03–05, or at least refit the power law.
- **One model family.** Answer length was learned from Qwen2.5; other families are more or less
  talkative. The energy-per-token law transfers across sizes; the answer-length model would need new
  measurements to transfer across families.
- **Answer length is the weak part:** on unseen prompts the typical error is about 48% (WP7). Requests
  for very long answers are under-predicted; the anomaly detector's range check warns about most of them.
- **"Run and measure on this GPU"** is present in the interface but switched off. It would reuse
  notebook 02's measurement code to compare the prediction with a live measurement.

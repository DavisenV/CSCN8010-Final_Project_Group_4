# Sustainable AI: energy-efficient prompting

CSCN8010 Final Project, Group 4. **Technical report:** [read online](https://davisenv.github.io/CSCN8010-Final_Project_Group_4/)
· [PDF](docs/technical_report.pdf)

A tool that predicts how much GPU energy a language model will use to answer a prompt,
before the model runs. It also flags unusual requests and suggests rewrites that ask for
a shorter answer, which saves energy.

- **Energy estimate (Module 1):** energy ≈ energy per token × predicted answer length. Model
  size sets the energy per token (measured on Qwen2.5 0.5B, 1.5B and 3B, with a fitted law
  for other sizes). A neural network predicts the answer length from the prompt.
- **Unusual request check:** an anomaly detector flags prompts unlike anything in the
  training data, very long predicted answers, and model sizes outside the measured range.
- **Rewrites, the "Improve" button (Module 2):** up to three versions of the prompt that ask
  for a shorter answer, each with its predicted saving and how close its meaning stays to
  the original.

![The app](documentation/images/gui/09-car-engine-rewrites-light.png)

## Results at a glance

All energy was measured on an NVIDIA RTX 3070: 1,311 measurements to build the models and
996 more on new prompts to test them (notebook 08). Details in
[reports/evaluation.md](reports/evaluation.md).

| | Result |
|---|---|
| Energy prediction, test set | R²(log) 0.64, typical error 38%, 73% within 2× |
| Energy prediction, prompts never seen | typical error 48%, 64% within 2× |
| Energy per token for an unmeasured model size | within 5.5% |
| Measured saving of the Improve rewrite | median 81% on new prompts |
| Improve button, top suggestion (measured) | saves a median 84%; uses more energy in 7.7% of cases |
| Anomaly detector | 4 of 5 stress prompts flagged; 1.4% false alarms on normal prompts |
| One day, 1,000,000 prompts (simulation) | 124.6 kWh → 29.2 kWh if every user accepts the suggestion (−77%) |

## Clone the repository

```bash
cd <your-project-folder>
git clone https://github.com/davisenv/CSCN8010-Final_Project_Group_4.git
```

## Start the application

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). It installs the
right Python version by itself. Run these commands from the repository root:

```bash
uv sync                        # once: install the packages into .venv
uv run python src/gui/app.py   # start the server
```

Then open **<http://127.0.0.1:8000>** in a browser. Press `Ctrl+C` in the terminal to stop it.

- **Loading time:** the models load in the background when the server starts (about
  10 seconds). If you submit a prompt before then, the page shows "Loading models…" and
  waits.
- **Internet on the first run:** `uv sync` downloads the packages (a few GB, mostly PyTorch).
  The first start of the app downloads two small sets of files from Hugging Face: the Qwen2.5
  tokenizer (to count prompt tokens, not the model itself) and the `all-MiniLM-L6-v2` sentence
  encoder. Both are cached for later runs.
- **No GPU needed:** the app only predicts energy and never runs the language models, so a
  laptop CPU is enough.
- **Another port:** set `PORT` to use a port other than 8000, for example
  `PORT=8080 uv run python src/gui/app.py`. In Windows PowerShell, run
  `$env:PORT=8080` first. The default is 8000 because macOS uses port 5000 for AirPlay.

**How to use it:**

1. Choose a model size, or **Custom** to enter FLOPs per token.
2. Type a prompt, or pick one under "Try an example".
3. Press **Submit** to see the predicted energy, or **Improve** to also get rewrites.
4. Press **Use this prompt** on a rewrite to accept it and see the new estimate.

The [user manual](documentation/user_manual.md) explains every part of the screen, the
warnings and how accurate the numbers are.

**Demo mode (without installing the project):** to show the interface on a computer that
only has Python, serve the page folder. It uses built-in sample data: real model outputs for
the five example prompts, and rough illustrative estimates for anything else.

```bash
python -m http.server 8765 -d src/gui
# open http://127.0.0.1:8765/templates/index.html
```

(On macOS and Linux the command may be `python3`.) The GUI's API, the screenshot gallery and
other details are in [src/gui/README.md](src/gui/README.md).

**Without uv:** `requirements.txt` lists the same packages for pip, in Python 3.14 or newer.
PyTorch with CUDA support comes from PyTorch's own package index, so add it:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
```

## Run the tests

```bash
uv run pytest
```

82 tests check the text features, the rewrite rules, the API's input checks, the logger and
the trained models. The run takes 10 seconds to a minute and a half, depending on the computer.

## Documentation

| Document | Contents |
|---|---|
| [docs/technical_report.pdf](docs/technical_report.pdf) | The technical report (also published with GitHub Pages from `docs/`) |
| [documentation/user_manual.md](documentation/user_manual.md) | How to use the app, with screenshots |
| [documentation/architecture.md](documentation/architecture.md) | How the parts fit together, the offline pipeline and the design decisions |
| [documentation/setup_guide.md](documentation/setup_guide.md) | Setting up a Windows PC with an NVIDIA GPU to run the notebooks |
| [documentation/literature_review.md](documentation/literature_review.md) | Background research |
| [reports/evaluation.md](reports/evaluation.md) | All results: predictor, anomaly detector, Improve button, simulation, live benchmark |

## Repository layout

```text
data/
  raw/                  measured GPU energy: Dolly prompts on Qwen2.5 models (02, tracked by DVC), live benchmark (08)
  processed/            prompt features used for training
model/
  energy_predictor/     answer-length model, preprocessing and energy-per-token law
  anomaly_detector/     unusual-request detector
notebooks/
  experiments/          01 measurement pilot, 02 data collection, 03 feature engineering, 08 live benchmark
  training_notebooks/   04 energy predictor, 05 anomaly detection, 06 prompt optimizer
  simulation/           07 data-center workload simulation
src/
  nlp/                  prompt parsing, text features, rewrite rules
  prediction/           EnergyEstimator: loads the models and predicts energy
  anomaly/              AnomalyDetector
  optimization/         recommender: estimate() and recommend(), used by the GUI
  simulation/           workload simulation helpers (notebook 07)
  utils/                config (paths, thresholds) and the SQLite request log
  gui/                  Flask server, page, styles and scripts
tests/                  pytest tests
scripts/                tag_parameters.py (one-time papermill set-up for notebook 07)
dvc.yaml, params.yaml   DVC pipeline for notebooks 03–07 and the simulation settings
dvc_remote/             DVC store for the raw measurements
reports/                evaluation.md, result tables (energy_estimates.csv, ...) and charts; executed/ = notebooks run by DVC
documentation/          user manual, architecture, setup guide, literature review, screenshots
docs/                   technical report: web page (GitHub Pages) and PDF
```

## Reproduce the models (DVC pipeline)

The trained models are already in `model/`, so the application does not need this step.
Notebooks 03 to 07 form a [DVC](https://dvc.org) pipeline (`dvc.yaml`): features → energy
predictor → anomaly detector → prompt optimizer → simulation.

```bash
uv run dvc pull
```

```bash
uv run dvc repro
```

`dvc pull` restores the raw measurements (`data/raw/measurements_dolly_qwen.csv`) from the
DVC store in `dvc_remote/`, which is part of the repository, so no account is needed.
`dvc repro` re-runs only the stages whose inputs changed; `uv run dvc status` shows what is out
of date and `uv run dvc dag` draws the graph. Simulation settings (requests per day, PUE, seed)
are in `params.yaml`. Executed copies of the notebooks are saved to `reports/executed/`.
Commit `dvc.lock` after a run. The stages are listed in
[documentation/architecture.md](documentation/architecture.md#41-dvc-pipeline).

Measuring energy needs a computer with an NVIDIA GPU, so notebooks 01, 02 and 08 are not DVC
stages. Follow [documentation/setup_guide.md](documentation/setup_guide.md) and run them by
hand. Notebooks 02 and 08 take a few hours and about 1.5 hours; each has a `TEST_MODE` for a
quick check first, and both skip finished measurements when run again. After new measurements
from notebook 02, run:

```bash
uv run dvc add data/raw/measurements_dolly_qwen.csv
```

```bash
uv run dvc push
```

```bash
uv run dvc repro
```

After adding a package with `uv add`, update `requirements.txt` with:

```bash
uv export --no-hashes -o requirements.txt
```

# Sustainable AI: energy-efficient prompting

CSCN8010 Final Project, Group 4.

A tool that predicts how much GPU energy a language model will use to answer a prompt,
before the model runs. It also flags unusual requests and suggests rewrites that ask for
a shorter answer, which saves energy.

- **Energy estimate:** energy ≈ energy per token × predicted answer length. Model size
  sets the energy per token (measured on Qwen2.5 0.5B, 1.5B and 3B, with a fitted law
  for other sizes). A neural network predicts the answer length from the prompt.
- **Unusual request check:** an anomaly detector flags prompts unlike anything in the
  training data, very long predicted answers, and model sizes outside the measured range.
- **Rewrites ("Improve"):** up to three shorter-answer versions of the prompt, each with
  its predicted saving and how close its meaning stays to the original.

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
- **Internet on the first run:** the first run downloads two small sets of files from
  Hugging Face: the Qwen2.5 tokenizer (to count prompt tokens, not the model itself) and
  the `all-MiniLM-L6-v2` sentence encoder. They are cached for later runs.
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

**Demo mode (no Python needed):** to show the interface without installing anything, serve
the page folder and use the built-in sample data. The sample values are real model
outputs for the five example prompts.

```bash
python3 -m http.server 8765 -d src/gui
# open http://127.0.0.1:8765/templates/index.html
```

The GUI's API, the screenshot gallery and other details are in
[src/gui/README.md](src/gui/README.md).

## Run the tests

```bash
uv run --with pytest pytest
```

The fast tests check the text features, the rewrite rules and the API's input checks. The
others load the trained models, so the whole run takes 15 seconds to a minute and a half,
depending on the computer.

## Repository layout

```text
data/
  raw/                  measured GPU energy for Dolly prompts on Qwen2.5 models
  processed/            prompt features used for training
model/
  energy_predictor/     answer-length model, preprocessing and energy-per-token law
  anomaly_detector/     unusual-request detector
notebooks/
  experiments/          01 measurement pilot, 02 data collection, 03 feature engineering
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
reports/                evaluation results and charts
documentation/          setup guide, literature review, screenshots
```

## Reproduce the measurements and models

Measuring energy needs a computer with an NVIDIA GPU. Follow
[documentation/setup_guide.md](documentation/setup_guide.md), then run the notebooks in
order (01 to 07). The trained models are already in `model/`, so the application does not
need this step.

Results are summarized in [reports/evaluation.md](reports/evaluation.md).

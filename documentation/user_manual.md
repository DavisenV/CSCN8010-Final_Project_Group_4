# User Manual: Energy-efficient prompting

This web app tells you **how much GPU energy a prompt will use before you run it**, and suggests a
**more energy-efficient version** of the prompt that asks for a shorter answer.

- **Module 1 (energy prediction):** predicts the energy of the model's answer, in joules.
- **Module 2 (the Improve button):** suggests rewrites of your prompt that use less energy, and shows
  how much each one saves.
- **Anomaly check:** warns you when a request is unusual or likely to be energy-hungry.

The app never runs the language model itself. It *predicts* the energy from the prompt and the model
size, so an estimate takes about a second.

![The app with an estimate](images/gui/02-car-engine-light.png)

---

## 1. Starting the app

### With the trained models (normal use)

You need the project set up once as described in [`setup_guide.md`](setup_guide.md) (`uv sync`).
Then, from the project's root folder:

```
uv run python src/gui/app.py
```

Open **http://127.0.0.1:8000** in a browser (Chrome, Edge or Firefox). Leave the terminal open while
you use the app; press `Ctrl + C` in it to stop the app.

- The models load in the background when the app starts (about 10 seconds). If you submit a prompt
  before they are ready, the page shows **"Loading models…"** and answers as soon as they are.
- If port 8000 is already used, pick another one and open that port instead:
  - Windows PowerShell (the VS Code terminal): `$env:PORT=8080; uv run python src/gui/app.py`
  - macOS / Linux: `PORT=8080 uv run python src/gui/app.py`

### Without the models (demo mode only)

To show the interface on a computer where the project is not set up, serve the page as plain files
(any Python 3 works):

```
python -m http.server 8765 -d src/gui
```

Then open **http://127.0.0.1:8765/templates/index.html**. A **Demo mode** badge appears in the top bar
(see [section 9](#9-demo-mode)).

---

## 2. A tour of the screen

| Area | What it holds |
|---|---|
| **Model** (left) | The model size: three Qwen2.5 presets (0.5B, 1.5B, 3B) or **Custom**. Below it: parameters, layers and FLOPs per token of the chosen model. |
| **Prompt** (middle) | The text box, a word and character count, the **Eraser**, example prompts, and the **Submit** and **Improve** buttons. |
| **Predicted energy** (right) | The estimate: a meter, the number, how it was calculated, and an everyday comparison. |
| **Top bar** | **How it works** (a short explanation), the light/dark theme switch, and the **Demo mode** badge when it applies. |
| **Bottom line** | The formula behind every estimate: *Energy ≈ Energy per token × Answer length*. |

On a phone or a narrow window the three areas are stacked.

---

## 3. Estimating the energy of a prompt

1. **Choose a model** in the Model panel. Bigger models use more energy per word they write.
2. **Type or paste your prompt** in the Prompt box, or click one of the examples under
   **Try an example**.
3. Click **Submit** (or press `Ctrl + Enter`, `⌘ + Enter` on a Mac).

The estimate appears on the right within about a second.

---

## 4. Reading the result

![Reading the estimate](images/gui/02-car-engine-light.png)

- **The big number** is the predicted GPU energy for the model's answer to your prompt. Switch the unit
  with **J / mWh / kWh** in the corner (1 mWh = 3.6 J; 1 kWh = 3,600,000 J).
- **The meter** uses a logarithmic scale from 10 J to 10 kJ: each labelled step is **ten times** more
  energy. The small **diamonds** mark a typical prompt for each preset model (0.5B: 138 J, 1.5B: 256 J,
  3B: 613 J), so you can see at a glance whether your prompt is cheap or expensive.
- **Energy per token × Answer length** shows how the number was calculated. A *token* is a word or part
  of a word.
  - *Energy per token* depends only on the model size (measured on our RTX 3070 GPU).
  - *Answer length* is the predicted number of tokens in the model's answer. This is the part that
    depends on your prompt, and the main reason two prompts differ.
- **Seconds of a 10 W LED** translates the energy into something familiar: the time a 10 W LED bulb
  could shine on the same energy.
- **Typical error** reminds you that this is a prediction (see [section 10](#10-how-accurate-is-it)).

> **The key idea:** the energy is driven by the length of the **answer**, not the length of the prompt.
> A long prompt that asks for a short answer uses *less* energy than a short prompt that asks for an
> essay.

---

## 5. The Improve button: a more efficient prompt

Click **Improve** to get up to three rewrites of your prompt that should get a shorter answer.
(If you have not submitted yet, Improve estimates the prompt first.)

![Suggested prompts](images/gui/09-car-engine-rewrites-light.png)

Each suggestion shows:

- **Save %** and the **predicted energy** of the rewrite. The best saving is listed first
  (**Best match**); click **Option 2** or **Option 3** to open the others.
- **The changes**: removed words are ~~struck through~~, added words are underlined.
- **Original vs Rewrite** bars comparing the two energies.
- **Meaning similarity** (0 to 1): how close the rewrite is to your original prompt in meaning.
  Suggestions below 0.85 are never shown.

Click **Use this prompt** to accept a suggestion. It replaces your prompt and the energy is estimated
again, so you can see the new number.

![After accepting a rewrite](images/gui/11-accepted-rewrite-light.png)

**How the suggestions are made.** The app removes filler and "be long" requests ("Could you please",
"in detail") and adds a length limit such as *"Please answer as briefly as possible, in one or two
sentences."* or *"Answer in one sentence."* It only shows a rewrite if the meaning stays close and the
predicted saving is at least 20%. Both length limits were tested on our GPU with new prompts: they cut
the measured energy by a median of about **81%**.

**Read the suggestion before you use it.** A shorter answer carries less detail. If you need a full
explanation, keep your original prompt.

### When there is no suggestion

![No suggestion](images/gui/04-no-suggestion-light.png)

*"This prompt already gets a short answer, so a rewrite could use more energy, not less"* means the app
found no rewrite worth suggesting. Usually the predicted answer is already short (under about 100
tokens). In our measurements, adding a length limit to such prompts often made the answer *longer*,
so the app stays silent instead.

---

## 6. Warnings: unusual requests

Below the panels, a yellow **Unusual request** box appears when the anomaly check finds something
out of the ordinary. Each line gives a reason in plain language.

![An unusual request](images/gui/05-long-text-light.png)

| Label | Meaning | What to do |
|---|---|---|
| **Unusual request** | The prompt is unlike the prompts the predictor learned from, e.g. a 3,600-word paste or a request for 100 items. The reasons list what is unusual. | Treat the number as a rough guess: it can be far off, usually too **low** for requests for very long answers. |
| **High energy** | The predicted answer is longer than for 95% of normal prompts. | Consider whether you need such a long answer; try **Improve**. |
| **Model extrapolated** | The model size is outside the measured range (0.5B to 3.1B parameters). | The energy per token comes from a fitted formula, not a measurement. |

---

## 7. Custom model sizes

Choose **Custom** in the Model panel to estimate for a model that is not a preset.

![A custom 7B model](images/gui/06-custom-7b-light.png)

- Enter the model's **FLOPs per token** (floating-point operations per generated token). For a typical
  model this is about **2 × the number of parameters**, so a 7-billion-parameter model is `14e9`.
- The app shows the parameter count it uses (FLOPs per token ÷ 2).
- **Layers** is optional: enter the model's number of transformer layers (for example 28 for
  Qwen2.5-7B). It is saved with each request, but it does not change the estimate, because the
  energy is predicted from the model size. Leave it empty if you don't know it.
- Sizes outside 0.5B–3.1B are marked **Model extrapolated** (see above).

---

## 8. Other controls

| Control | What it does |
|---|---|
| **Try an example** | Fills in a sample prompt: Car engine, Short story, Extract year (no suggestion), Long text (unusual request) and Custom 7B. |
| **⋯** (next to the examples) | Opens every demo state, including loading and an empty submit. These use sample data, even when the models are running. |
| **Eraser** | Clears the prompt and the results. **Undo** appears for five seconds. |
| **How it works** | A short explanation of the estimate and the meter. |
| **Theme** (moon/sun icon) | Switches between light and dark. |
| **Training time** | An optional course record. It does **not** change the estimate: training happens before a prompt is answered. |
| **Run and measure on this GPU** | Not available in this version (always off). Measurements were made separately, in the project notebooks. |

Keyboard: every control works with `Tab` and `Enter`; `Ctrl + Enter` (`⌘ + Enter`) submits.

## 9. Demo mode

The **Demo mode** badge in the top bar means the page is **not** connected to the trained models. It
appears when the page is opened without the Python app (section 1), when the app is not running, or
with `?mock=1` in the address.

- The five example prompts show **real, recorded** results of the trained models.
- **Any other prompt gets an illustrative estimate** from a simple rule of thumb, and the page says so.
  Do not use these numbers for anything.
- Nothing is logged in demo mode.

To get real estimates, start the app as in [section 1](#1-starting-the-app) and reload the page.

---

## 10. How accurate is it?

The estimates come from a model trained on **1,311 energy measurements** of Qwen2.5 models on one
NVIDIA RTX 3070 GPU, and were checked against **996 new measurements** of prompts the model had never
seen (see `reports/evaluation.md`).

- **Energy per token is reliable:** it predicted a model size it had not seen within 6%.
- **The answer length is the hard part.** On new prompts the typical error is about **±48%**, and about
  **two in three** predictions are within a factor of 2 of the measured energy; this is the line shown
  under every estimate. (On the test set used during training the error was lower, ±38%, but those
  prompts were more alike.) Use the number to *compare* prompts and models, not as an exact value.
- **Requests for very long answers are under-estimated**, for example "write a 2,000-word essay" or
  "list 100 ideas". The Unusual request warning flags most of these.
- The numbers are **GPU energy only**, on one consumer GPU. A data center uses additional energy for
  cooling and other hardware, and server GPUs that process many requests together use less per prompt.

---

## 11. Privacy: what is saved

When the app runs with the trained models, it **saves the prompts you type** as plain text in the
`logs/` folder:

- `logs/requests.db`: every estimate and every accepted suggestion.
- `logs/gui_feedback.jsonl`: the accepted suggestions.

The folder is excluded from Git, but **do not type personal or confidential information**, and delete
the `logs/` folder before sharing a copy of the project. Demo mode saves nothing.

---

## 12. Troubleshooting

| Problem | Solution |
|---|---|
| The page doesn't open | Check that the terminal still shows the app running and that you used `http://127.0.0.1:8000`. |
| An error that the address or port is already in use, when starting | Another program uses port 8000. Stop it, or start the app on another port (section 1). |
| **Demo mode** appears although the app is running | Reload the page. Check that the address is the app's (port 8000), not the plain file server (port 8765). |
| **"Loading models…"** for a long time | The first start downloads the sentence-embedding model (about 90 MB) if it is not cached yet. Wait for it to finish; check the terminal for errors. |
| **"The estimate service couldn't complete this request"** | The app hit an error. The terminal shows the details. Try again; restart the app if it persists. |
| The prompt is rejected as too long | The limit is 100,000 characters. |
| `ModuleNotFoundError` when starting | Run `uv sync` in the project folder first, and start the app with `uv run`. |

---

*For developers: the page's JSON API, the logs' format and the screenshot gallery are described in
[`src/gui/README.md`](../src/gui/README.md). How the parts of the project fit together is in
[`architecture.md`](architecture.md).*

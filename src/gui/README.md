# Prompt energy: web interface (WP3)

One page that predicts the GPU energy of a prompt's answer before the model runs,
explains the number, and suggests shorter-answer rewrites ("Improve").

A Flask server (`app.py`) serves the page and a small JSON API that calls
`src/optimization/recommender.py`. The page is plain HTML, CSS and JavaScript: no build
step, no framework, no CDN. The Inter font is self-hosted, so the page works offline.

## Folder structure

```
src/gui/
├── app.py                  Flask server: the page, the gallery and the /api/* routes
├── templates/
│   ├── index.html          the app page
│   └── gallery.html        WP8 screenshot gallery (loads index.html in a frame)
└── static/
    ├── css/style.css       design tokens (dark and light), layout, components
    ├── js/app.js           UI logic: state, rendering, dial, rewrites, events
    ├── js/mock.js          window.MockAPI: offline answers for the sample prompts
    └── fonts/              Inter variable (woff2) and its OFL licence
```

Asset paths in the templates are relative (`../static/...`), so the page loads the same
way when Flask serves it at `/` and when a static file server serves it at
`/templates/index.html`.

## Run it

**With the trained models** (from the repository root):

```bash
uv run python src/gui/app.py
# open http://127.0.0.1:8000
```

The port is 8000 because macOS uses 5000 for AirPlay. Set `PORT=8080` (or any port) to
change it. On start-up a background thread loads the models (about 10 s). A request sent
before they are ready waits for them, and the page shows "Loading models…".

**Without Python** (offline sample data only):

```bash
python3 -m http.server 8765 -d src/gui
# open http://127.0.0.1:8765/templates/index.html
```

## Live API or demo mode

`app.js` always calls the API first. It switches to `window.MockAPI` and shows a
**Demo mode** badge in the top bar when:

- the URL has `?mock=1`, or the page is opened as a `file:` URL;
- the request fails to reach a server, or gets 404, 405, 501, 502, 503 or 504;
- the server answers with an HTML page instead of JSON (a static file server).

Any other error status (400, 500) shows "The estimate service couldn't complete this
request" under the prompt, and the page stays in live mode.

`mock.js` replays real outputs of `estimate()` and `recommend()` for the five sample
prompts (car engine, short story, extract year, long text, custom 7B), including the
estimate after each rewrite is accepted. Other prompts get a rough keyword guess, priced
with the measured energy per token of each model (the fitted law
J/token = 7.624e-7 · N^0.7108 for custom sizes). The page labels those estimates as
illustrative.

## API

All bodies are JSON. `n_params` is the model's parameter count. For a custom model the
page sends `FLOPs per token ÷ 2`. `n_layers` is optional: the page sends the preset's layer
count, or what the user typed under Custom (`null` when left empty). The trained models
predict from `n_params` only, so `n_layers` is recorded in the log but does not change the
estimate.

| Route | Request | Response |
| --- | --- | --- |
| `POST /api/estimate` | `{"prompt": str, "n_params": number, "n_layers": int or null}` | the dict from `recommender.estimate()` without `features`; one row is added to `logs/requests.db` |
| `POST /api/recommend` | `{"prompt": str, "n_params": number, "n_layers": int or null}` | `{"suggestions": recommender.recommend(...)}`, up to 3 |
| `POST /api/log` | `{prompt, settings, estimate, suggestion, accepted}` | `{"ok": true}`; one JSON line is added to `logs/gui_feedback.jsonl` and one row to `logs/requests.db` |
| `GET /api/health` | none | `{"ok": true, "models_ready": bool}` |

Estimate fields: `pred_output_tokens`, `j_per_token`, `pred_energy_j`, `pred_energy_mwh`,
`pred_energy_kwh`, `is_anomaly`, `high_energy`, `model_extrapolated`, `reasons`.
Suggestion fields: `prompt`, `similarity`, `pred_energy_j`, `saving_pct`.

Input rules: `prompt` must be non-empty text of at most 100,000 characters, and
`n_params` a positive number up to 10¹³. `n_layers`, if given, must be a whole number from 1
to 1,000 (`MAX_LAYERS` in `src/utils/config.py`). The page checks these limits before
sending and says which one was exceeded. Bad input gets `400 {"error": "..."}`. A server
failure gets `500 {"error": "..."}`, and the traceback goes to the server log. On
`/api/log`, `settings`, `estimate` and `suggestion` must each be an object or `null`.

## Logs

**The prompts users type are stored as plain text** in `logs/`. The folder is in
`.gitignore`, but delete test entries before sharing a copy of the project.

| File | What goes in |
| --- | --- |
| `logs/requests.db` | SQLite, table `requests`: every estimate (`accepted` = 0) and every accepted rewrite (`accepted` = 1) |
| `logs/gui_feedback.jsonl` | what is sent to `/api/log`, which the page calls when a rewrite is accepted |

Accepting a rewrite adds two rows to the database: the accept, and the estimate of the new
prompt. Estimates record `n_params` and `n_layers` as settings. Demo mode logs nothing. A database
error is written to the server log and the request still succeeds.

Read the database with `read_log()` from `src/utils/logger.py`:

```bash
uv run python -c "import sys; sys.path.insert(0, 'src'); from utils.logger import read_log; print(read_log().tail())"
```

Example:

```bash
curl -s -X POST http://127.0.0.1:8000/api/estimate -H 'Content-Type: application/json' \
  -d '{"prompt": "Could you please explain in detail how a car engine works?", "n_params": 1543714304}'
# {"pred_output_tokens": 357.07, "j_per_token": 2.59, "pred_energy_j": 924.68, ...}
```

## Sample states

The **⋯** button next to "Try an example" opens a dialog with every demo state: empty
start, car engine, short story, no suggestion, long text, custom 7B, empty submit and
loading. These run on the offline sample data even when the server is up.

## Screenshots (WP8)

The gallery puts the app into each of 11 states in a 1366 × 768 frame. Open it through
a server, because a `file:` page cannot reach into its frame:

- Flask: `http://127.0.0.1:8000/gallery`
- static server: `http://127.0.0.1:8765/templates/gallery.html`

**Save PNG** exports the current state, and **Export all 22 PNGs** downloads a ZIP of
every state in both themes. Use Chrome or Edge.

URL options: `?scene=1..11`, `&theme=dark|light`, and `&bare=1`, which shows only the
frame for headless screenshots. When the state is ready, the gallery sets
`<body data-ready="1">`, or `"error"` with the reason in `#status`. The app's own
`?capture=1` option (used by the gallery) turns animation off and makes the sample data
answer at once.

The current set is in [`documentation/images/gui/`](../../documentation/images/gui/):
22 desktop images, plus the car engine rewrites at 390 px wide in both themes.

| # | State | Values shown |
| --- | --- | --- |
| 01 | Empty start | none |
| 02 | Car engine, 1.5B | 924.7 J (357.1 tokens × 2.59 J/token) |
| 03 | Short story, 3B | 1,370.3 J |
| 04 | No suggestion: the answer is already short | 91.5 J, no rewrites |
| 05 | Long text (3,603 words) flagged as unusual | 1,671.8 J, five reasons |
| 06 | Custom 7B, outside the measured range | 3,133.5 J, high energy and extrapolated |
| 07 | Empty submit | error message |
| 08 | Loading models | skeletons |
| 09 | Car engine rewrites | saves 89.0 %, 87.5 %, 84.7 % |
| 10 | Story rewrites | saves 86.5 %, 79.4 % |
| 11 | Rewrite accepted | 924.7 J → 101.9 J |

## Accessibility notes

- Every control works from the keyboard. Cmd/Ctrl + Enter submits.
- Results are announced through a `role="status"` live region. Errors and warnings use
  `role="alert"`.
- Rewrites mark removed words with a strikethrough and added words with an underline,
  so colour is never the only signal.
- `prefers-reduced-motion` turns off the count-up and needle animations. `forced-colors`
  (Windows high contrast) is supported.

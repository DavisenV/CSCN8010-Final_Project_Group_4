"""WP6: data-center workload simulation.

Simulates one day of traffic (default 1,000,000 prompts drawn from Dolly) served by a
mix of Qwen2.5 model sizes, with the Improve button adopted by 0/25/50/100% of users.
Reports total energy (kWh), CO2 for a choice of grids, and electricity cost.

Speed trick: the predictor only runs once per (unique prompt, model). The 1M requests
are then sampled from that table with numpy, so the whole day runs in seconds on a CPU.

Names marked `# CHECK` are guesses about the repo; adjust them if they differ.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Assumptions (all of them can be changed from the notebook)
# ----------------------------------------------------------------------------

# Qwen2.5 models in the dataset. build_request() leaves n_layers / hidden_size as NaN,
# so they are filled from here. n_params must match what features.csv uses
# (model_specs() snaps them to the values found there).
MODELS: dict[str, dict] = {
    "Qwen2.5-0.5B": {"n_params": 0.5e9, "n_layers": 24, "hidden_size": 896},
    "Qwen2.5-1.5B": {"n_params": 1.5e9, "n_layers": 28, "hidden_size": 1536},
    "Qwen2.5-3B": {"n_params": 3.0e9, "n_layers": 36, "hidden_size": 2048},
}

# Share of the day's requests served by each model (assumption: small models take
# most of the traffic, as in a typical tiered deployment).
DEFAULT_MODEL_MIX = {"Qwen2.5-0.5B": 0.5, "Qwen2.5-1.5B": 0.3, "Qwen2.5-3B": 0.2}

ADOPTION_RATES = (0.0, 0.25, 0.50, 1.0)

# Grid carbon intensity in gCO2e per kWh.
#   Ontario: 73.8 g/kWh, 2024 average (The Atmospheric Fund, carbon.taf.ca/2024/electricity-grid)
#   Coal-heavy: 820 g/kWh, IPCC AR5 life-cycle median for coal power
GRIDS = {"Ontario": 74.0, "Coal-heavy": 820.0}

# Electricity price per kWh. 0.142 CAD = Ontario 2023 average system cost of $142/MWh
# (C.D. Howe Institute, "Powering Ahead", 2025).
PRICE_PER_KWH = 0.142
CURRENCY = "CAD"

# Power usage effectiveness. 1.0 = GPU energy only (what the dataset measured).
# Use ~1.2-1.5 to include cooling and other data-center overhead.
PUE = 1.0

# Measured saving of concise prompts in the dataset (117 pairs). Used when WP1's
# recommender is not available.
MEASURED_CONCISE_SAVING = 0.81

# The exact concise suffix of notebook 02 (fallback only: load_prompts uses the variant column)
CONCISE_SUFFIX = "\n\nPlease answer as briefly as possible, in one or two sentences."
PROMPT_COLUMN_CANDIDATES = ("prompt", "instruction", "prompt_text", "text")  # CHECK
N_PARAMS_COLUMN = "n_params"  # CHECK: column name in features.csv


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def find_repo_root(start: Path | None = None) -> Path:
    """Walk up from `start` until a folder holding both src/ and data/ is found."""
    here = Path(start or Path.cwd()).resolve()
    for p in (here, *here.parents):
        if (p / "src").is_dir() and (p / "data").is_dir():
            return p
    raise FileNotFoundError("Could not find the repo root (a folder with src/ and data/).")


def _prompt_column(df: pd.DataFrame) -> str:
    for c in PROMPT_COLUMN_CANDIDATES:
        if c in df.columns:
            return c
    raise KeyError(
        f"No prompt column found. Columns are: {list(df.columns)}. "
        "Add the right name to PROMPT_COLUMN_CANDIDATES."
    )


def load_prompts(csv_path: Path | str, drop_concise: bool = True) -> list[str]:
    """Unique prompts from the measurements file.

    The concise variants (original + CONCISE_SUFFIX) are dropped by default: they are
    what Improve produces, so they should not also appear as incoming traffic.
    """
    df = pd.read_csv(csv_path)
    if drop_concise and "variant" in df.columns:
        df = df[df["variant"] == "original"]   # the reliable way: notebook 02 labels every row
    prompts = df[_prompt_column(df)].dropna().astype(str).str.strip()
    if drop_concise and "variant" not in df.columns and CONCISE_SUFFIX.strip():
        prompts = prompts[~prompts.str.endswith(CONCISE_SUFFIX.strip())]
    prompts = prompts[prompts.str.len() > 0]
    return sorted(set(prompts))


def load_dolly_15k(limit: int | None = None, seed: int = 0) -> list[str]:
    """Optional: the full databricks-dolly-15k instructions (needs `uv add datasets`)."""
    from datasets import load_dataset

    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    prompts = sorted({str(x).strip() for x in ds["instruction"] if str(x).strip()})
    if limit and limit < len(prompts):
        rng = np.random.default_rng(seed)
        prompts = list(rng.choice(prompts, size=limit, replace=False))
    return prompts


def model_specs(features_csv: Path | str | None = None,
                models: dict[str, dict] | None = None) -> dict[str, dict]:
    """Copy of MODELS with n_params snapped to the exact values in features.csv.

    If features.csv stores e.g. 494_032_768 instead of 0.5e9, the predictor sees the
    same number it was trained on. Falls back to MODELS when the file or column is missing.
    """
    specs = {k: dict(v) for k, v in (models or MODELS).items()}
    if features_csv is None or not Path(features_csv).exists():
        return specs
    cols = pd.read_csv(features_csv, nrows=0).columns
    if N_PARAMS_COLUMN not in cols:
        print(f"[model_specs] '{N_PARAMS_COLUMN}' not in features.csv; using defaults.")
        return specs
    seen = np.sort(pd.read_csv(features_csv, usecols=[N_PARAMS_COLUMN])[N_PARAMS_COLUMN]
                   .dropna().unique())
    for spec in specs.values():
        nearest = seen[np.argmin(np.abs(np.log(seen) - np.log(spec["n_params"])))]
        spec["n_params"] = float(nearest)
    return specs


# ----------------------------------------------------------------------------
# Step 1: predict energy once per (unique prompt, model)
# ----------------------------------------------------------------------------

def predict_unique(prompts: list[str], specs: dict[str, dict], estimator, tokenizer,
                   build_request: Callable, verbose: bool = True) -> pd.DataFrame:
    """Long table: prompt, model, n_params, pred_output_tokens, pred_energy_j."""
    out = []
    for model, spec in specs.items():
        rows = []
        for i, p in enumerate(prompts):
            rows.append(build_request(p, spec["n_params"], tokenizer))
            if verbose and (i + 1) % 500 == 0:
                print(f"  {model}: built {i + 1}/{len(prompts)}")
        feats = pd.concat(rows, ignore_index=True)
        # build_request leaves the architecture columns empty: fill them per model.
        for col in ("n_layers", "hidden_size"):
            if col in feats.columns:
                feats[col] = feats[col].fillna(spec[col])
            else:
                feats[col] = spec[col]
        pred = estimator.predict(feats, list(prompts)).reset_index(drop=True)
        out.append(pd.DataFrame({
            "prompt": list(prompts),
            "model": model,
            "n_params": spec["n_params"],
            "pred_output_tokens": pred["pred_output_tokens"].to_numpy(),
            "pred_energy_j": pred["pred_energy_j"].to_numpy(),
        }))
        if verbose:
            print(f"{model}: mean {out[-1]['pred_energy_j'].mean():.1f} J per prompt")
    return pd.concat(out, ignore_index=True)


# ----------------------------------------------------------------------------
# Step 2: how much would Improve save on each (prompt, model)?
# ----------------------------------------------------------------------------

def add_savings_from_recommender(table: pd.DataFrame, recommend: Callable,
                                 max_prompts: int | None = 300, seed: int = 0,
                                 verbose: bool = True) -> pd.DataFrame:
    """Saving fraction per row from WP1's recommend(prompt, n_params).

    The best suggestion's saving_pct is used; an empty list means no suggestion (0%).
    recommend() is slow (embeddings + predictions), so by default only `max_prompts`
    prompts are scored per model and the rest get that model's average saving.
    Set max_prompts=None to score every prompt.
    """
    table = table.copy()
    table["saving"] = np.nan
    table["scored"] = False
    rng = np.random.default_rng(seed)
    for model, idx in table.groupby("model").groups.items():
        idx = np.asarray(idx)
        chosen = idx if (max_prompts is None or len(idx) <= max_prompts) else \
            rng.choice(idx, size=max_prompts, replace=False)
        for j, i in enumerate(chosen):
            suggestions = recommend(table.at[i, "prompt"], table.at[i, "n_params"]) or []
            best = max((s.get("saving_pct", 0.0) for s in suggestions), default=0.0)
            table.at[i, "saving"] = float(np.clip(best / 100.0, 0.0, 0.99))
            table.at[i, "scored"] = True
            if verbose and (j + 1) % 50 == 0:
                print(f"  {model}: scored {j + 1}/{len(chosen)}")
        mean_saving = table.loc[chosen, "saving"].mean()
        table.loc[idx, "saving"] = table.loc[idx, "saving"].fillna(mean_saving)
        if verbose:
            share = (table.loc[chosen, "saving"] > 0).mean()
            print(f"{model}: suggestion for {share:.0%} of prompts, "
                  f"mean saving {mean_saving:.1%} over all prompts")
    table["saving_source"] = "WP1 recommend()"
    return table


def add_fallback_savings(table: pd.DataFrame, saving: float = MEASURED_CONCISE_SAVING,
                         min_output_tokens: float | None = None) -> pd.DataFrame:
    """Flat saving when WP1 is not available.

    min_output_tokens: only prompts whose predicted answer is at least this long get a
    suggestion (mimics "suggest only when the answer is long"). None = every prompt.
    """
    table = table.copy()
    eligible = np.ones(len(table), bool) if min_output_tokens is None else \
        table["pred_output_tokens"].to_numpy() >= min_output_tokens
    table["saving"] = np.where(eligible, saving, 0.0)
    table["saving_source"] = f"flat {saving:.0%} (measured concise saving)"
    return table


# ----------------------------------------------------------------------------
# Step 3: simulate the day
# ----------------------------------------------------------------------------

def simulate_day(table: pd.DataFrame, adoption: float, model_mix: dict[str, float],
                 n_requests: int = 1_000_000, pue: float = PUE, seed: int = 42) -> dict:
    """Energy of one day of traffic.

    Each request draws a prompt (uniform over the unique prompts) and a model (by
    model_mix). With probability `adoption` the user accepts the Improve suggestion and
    the request uses (1 - saving) of the energy. The same seed gives the same requests
    for every adoption rate, so differences between scenarios come only from Improve.
    """
    models = list(model_mix)
    energy = table.pivot(index="prompt", columns="model", values="pred_energy_j")[models]
    saving = table.pivot(index="prompt", columns="model", values="saving")[models]
    E, S = energy.to_numpy(), saving.to_numpy()

    rng = np.random.default_rng(seed)
    w = np.array([model_mix[m] for m in models], float)
    p_idx = rng.integers(0, E.shape[0], n_requests)
    m_idx = rng.choice(len(models), size=n_requests, p=w / w.sum())
    adopted = rng.random(n_requests) < adoption

    joules = E[p_idx, m_idx] * (1.0 - adopted * S[p_idx, m_idx]) * pue
    kwh = joules / 3.6e6
    by_model = np.bincount(m_idx, weights=kwh, minlength=len(models))
    return {
        "requests": n_requests,
        "adopted_share": adopted.mean(),
        "energy_kwh": kwh.sum(),
        "mean_j_per_request": joules.mean(),
        **{f"kwh_{m}": v for m, v in zip(models, by_model)},
    }


def run_scenarios(table: pd.DataFrame, model_mix: dict[str, float] | None = None,
                  adoption_rates: Iterable[float] = ADOPTION_RATES,
                  grids: dict[str, float] | None = None, price_per_kwh: float = PRICE_PER_KWH,
                  n_requests: int = 1_000_000, pue: float = PUE, seed: int = 42) -> pd.DataFrame:
    """One row per (adoption rate, grid) with kWh, CO2 and cost."""
    model_mix = model_mix or DEFAULT_MODEL_MIX
    grids = grids or GRIDS
    rows = []
    for a in adoption_rates:
        day = simulate_day(table, a, model_mix, n_requests, pue, seed)
        for grid, g_per_kwh in grids.items():
            rows.append({
                "adoption_pct": int(round(a * 100)),
                "grid": grid,
                "grid_g_per_kwh": g_per_kwh,
                **day,
                "co2_kg": day["energy_kwh"] * g_per_kwh / 1000.0,
                f"cost_{CURRENCY.lower()}": day["energy_kwh"] * price_per_kwh,
            })
    res = pd.DataFrame(rows)
    base = res[res["adoption_pct"] == res["adoption_pct"].min()].set_index("grid")["energy_kwh"]
    res["saving_vs_no_improve_pct"] = 100 * (1 - res["energy_kwh"] / res["grid"].map(base))
    return res


# ----------------------------------------------------------------------------
# Step 4: charts and write-up
# ----------------------------------------------------------------------------

_BLUE, _ORANGE, _AQUA = "#257de0", "#f47230", "#00b894"
_TEXT, _MUTED, _GRID = "#191919", "#666666", "#e6e6e6"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_MUTED)
    ax.tick_params(colors=_MUTED)
    ax.yaxis.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_energy(results: pd.DataFrame, path: Path | str, title_suffix: str = ""):
    """Stacked bars: kWh per day by model size, one bar per adoption rate."""
    import matplotlib.pyplot as plt

    day = results.drop_duplicates("adoption_pct").sort_values("adoption_pct")
    model_cols = [c for c in day.columns if c.startswith("kwh_")]
    colors = [_BLUE, _ORANGE, _AQUA][: len(model_cols)]
    x = [f"{a}%" for a in day["adoption_pct"]]

    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    bottom = np.zeros(len(day))
    for col, color in zip(model_cols, colors):
        ax.bar(x, day[col], bottom=bottom, width=0.6, color=color,
               edgecolor="white", linewidth=1.5, label=col.removeprefix("kwh_"))
        bottom += day[col].to_numpy()
    for xi, total in zip(x, bottom):
        ax.annotate(f"{total:,.1f} kWh", (xi, total), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=9, color=_TEXT)
    _style(ax)
    ax.set_xlabel("Improve adoption rate", color=_TEXT)
    ax.set_ylabel("Energy per day (kWh)", color=_TEXT)
    n = int(day["requests"].iloc[0])
    ax.set_title(f"Daily energy for {n:,} prompts{title_suffix}", color=_TEXT, loc="left")
    handles, labels = ax.get_legend_handles_labels()  # legend order = stack order, top first
    ax.legend(handles[::-1], labels[::-1], frameon=False, loc="upper right", fontsize=9)
    ax.set_ylim(0, bottom.max() * 1.15)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return fig


def plot_co2(results: pd.DataFrame, path: Path | str):
    """One panel per grid (separate y-axes: the grids differ ~10x)."""
    import matplotlib.pyplot as plt

    grids = list(dict.fromkeys(results["grid"]))
    fig, axes = plt.subplots(1, len(grids), figsize=(4 * len(grids), 4), dpi=150)
    axes = np.atleast_1d(axes)
    for ax, grid in zip(axes, grids):
        d = results[results["grid"] == grid].sort_values("adoption_pct")
        x = [f"{a}%" for a in d["adoption_pct"]]
        ax.bar(x, d["co2_kg"], width=0.6, color=_BLUE)
        for xi, v in zip(x, d["co2_kg"]):
            ax.annotate(f"{v:,.1f}", (xi, v), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=_TEXT)
        _style(ax)
        g = d["grid_g_per_kwh"].iloc[0]
        ax.set_title(f"{grid} ({g:.0f} g/kWh)", color=_TEXT, loc="left", fontsize=11)
        ax.set_xlabel("Improve adoption rate", color=_TEXT)
        ax.set_ylim(0, d["co2_kg"].max() * 1.15)
    axes[0].set_ylabel("CO₂ per day (kg)", color=_TEXT)
    fig.suptitle("Daily CO₂ by grid and Improve adoption", color=_TEXT, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    return fig


WP6_START, WP6_END = "<!-- WP6:start -->", "<!-- WP6:end -->"


def markdown_section(results: pd.DataFrame, table: pd.DataFrame, model_mix: dict[str, float],
                     price_per_kwh: float = PRICE_PER_KWH, pue: float = PUE,
                     energy_png: str = "visualizations/07_simulation_energy.png",
                     co2_png: str = "visualizations/07_simulation_co2.png") -> str:
    """Short write-up for reports/evaluation.md (image paths relative to reports/)."""
    cost_col = f"cost_{CURRENCY.lower()}"
    n = int(results["requests"].iloc[0])
    wide = results.pivot_table(index="adoption_pct", columns="grid", values="co2_kg")
    day = results.drop_duplicates("adoption_pct").set_index("adoption_pct").sort_index()
    grids = list(dict.fromkeys(results["grid"]))

    lines = ["| Improve adoption | Energy (kWh/day) | Saving | "
             + " | ".join(f"CO₂ {g} (kg)" for g in grids) + f" | Cost ({CURRENCY}/day) |",
             "|---:|---:|---:|" + "---:|" * len(grids) + "---:|"]
    for a, r in day.iterrows():
        lines.append(f"| {a}% | {r['energy_kwh']:,.1f} | {r['saving_vs_no_improve_pct']:.1f}% | "
                     + " | ".join(f"{wide.loc[a, g]:,.1f}" for g in grids)
                     + f" | {r[cost_col]:,.2f} |")

    base, full = day.iloc[0], day.iloc[-1]
    grid_txt = ", ".join(f"{g} {results.loc[results.grid == g, 'grid_g_per_kwh'].iloc[0]:.0f} g/kWh"
                         for g in grids)
    mix_txt = ", ".join(f"{m} {w:.0%}" for m, w in model_mix.items())
    src = table["saving_source"].iloc[0] if "saving_source" in table else "n/a"
    scored = table[table["scored"]] if "scored" in table else table
    sugg = (scored["saving"] > 0).mean()

    return f"""## Data-center workload simulation (WP6)

We simulated one day of traffic for a data center: {n:,} prompts drawn from the
{table['prompt'].nunique():,} unique Dolly prompts in our dataset, served by a model mix of
{mix_txt}. The energy of each prompt comes from the Module 1 predictor (`EnergyEstimator`),
run once per unique prompt and model and then sampled up to the full day. Improve savings
come from {src}; a suggestion exists for {sugg:.0%} of prompt/model pairs. Grid intensity:
{grid_txt}. Electricity price: {price_per_kwh} {CURRENCY}/kWh. PUE: {pue}.

{chr(10).join(lines)}

Without Improve the day uses {base['energy_kwh']:,.1f} kWh ({base['mean_j_per_request']:,.0f} J per
prompt). If every user accepted the suggestion, this falls to {full['energy_kwh']:,.1f} kWh, a
{full['saving_vs_no_improve_pct']:.0f}% saving, or about {(base['energy_kwh'] - full['energy_kwh']) * 365 / 1000:,.1f} MWh
per year. The same workload emits about {wide.iloc[0].max() / wide.iloc[0].min():.0f}x more CO₂ on the
{wide.iloc[0].idxmax()} grid than on the {wide.iloc[0].idxmin()} grid.

![Daily energy per scenario]({energy_png})

![Daily CO2 per scenario]({co2_png})

**Limitations.** Energy is GPU energy measured on one RTX 3070 (PUE {pue} adds no cooling or
idle power); a production data center with batching on server GPUs would use less per prompt.
The predictor's typical error is about 48% per prompt on prompts it has not seen (WP7), which
largely averages out over a million prompts but any systematic bias does not. Prompts are drawn uniformly from Dolly,
and the model mix and adoption rates are assumptions, not observed behaviour.
"""


def write_section(evaluation_md: Path | str, section: str) -> None:
    """Insert or replace the WP6 section in evaluation.md (between WP6 markers)."""
    path = Path(evaluation_md)
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    block = f"{WP6_START}\n{section.strip()}\n{WP6_END}"
    if WP6_START in text and WP6_END in text:
        before, rest = text.split(WP6_START, 1)
        after = rest.split(WP6_END, 1)[1]
        text = before + block + after
    else:
        text = text.rstrip() + "\n\n" + block + "\n"
    path.write_text(text, encoding="utf-8")


def to_markdown(df: pd.DataFrame, fmt: str = "{:,.1f}") -> str:
    """Small markdown table without the optional `tabulate` dependency."""
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|---" + "|---:" * len(df.columns) + "|"]
    for idx, row in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (int, float, np.number)) else str(v) for v in row]
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)

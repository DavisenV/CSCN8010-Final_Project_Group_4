# Setup Guide (Windows + NVIDIA GPU, using uv)

This gets a computer ready to run the project notebooks. Do it once. Tested on Windows with an NVIDIA RTX 3070.

## 1. Check the GPU driver

Open a terminal and run:

```
nvidia-smi
```

You should see your GPU's name and a **"CUDA Version"** in the top-right. If the command isn't found, install the latest driver from https://www.nvidia.com/Download/index.aspx and restart.

## Clone the project

```bash
cd <your-projects-folder>
git clone https://github.com/davisenv/CSCN8010-Final_Project_Group_4.git
```

## 2. Install uv

Follow https://docs.astral.sh/uv/getting-started/installation/. uv installs the right Python version for you, so you don't need to install Python separately.

## 3. Install the project's packages

The project already has a `pyproject.toml`, which lists the packages. From the project's root folder, run:

```bash
uv sync
```

This creates a `.venv` folder with everything installed. Don't commit `.venv/`; it should be in `.gitignore`.

### How PyTorch gets GPU support

A plain PyTorch install on Windows is the **CPU-only** version. The bottom of `pyproject.toml` tells uv to get PyTorch from NVIDIA CUDA's package index instead:

```toml
[[tool.uv.index]]
name = "pytorch-cu132"
url = "https://download.pytorch.org/whl/cu132"
explicit = true

[tool.uv.sources]
torch = [{ index = "pytorch-cu132" }]
```

`cu132` means CUDA 13.2. Your driver's "CUDA Version" from step 1 must be **13.2 or higher**. If it's lower, update the driver; that's easier than changing the index.

## 4. Check it worked

```
uv run python -c "import torch, transformers, pynvml; pynvml.nvmlInit(); print(torch.__version__, torch.cuda.is_available(), transformers.__version__, pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0)))"
```

Expected output (versions may be newer):

```
2.15.0+cu132 True 5.25.0 NVIDIA GeForce RTX 3070
```

- If the torch version ends in `+cpu` or it prints `False`, run `uv sync --reinstall-package torch`.
- `pynvml` comes from the package **`nvidia-ml-py`** (the names differ).

## 5. Run the notebooks

- **VS Code:** install the Python and Jupyter extensions, open a notebook, then choose the project's `.venv` in the kernel picker (top right).
- **Browser:** `uv run --with jupyter jupyter lab`

## Adding packages later

Use `uv add <package>` in the terminal, then restart the notebook kernel. Don't use `pip install` or `%pip`, because uv environments don't include pip.

To produce the `requirements.txt` the protocol asks for:

```
uv export --no-hashes -o requirements.txt
```

## Packages used so far

| Package | What it's for |
|---|---|
| `torch` | Running the LLMs on the GPU |
| `transformers` | Downloading and running LLMs (GPT-2, Qwen, …) from Hugging Face |
| `nvidia-ml-py` | Reading the GPU's built-in energy meter (`import pynvml`) |
| `codecarbon` | Whole-computer energy (CPU + GPU + RAM) and CO₂ estimates |
| `numpy`, `pandas`, `matplotlib` | Data tables and charts |
| `scikit-learn` | Linear regression, Random Forest, scaling, PCA (notebook 04) |
| `sentence-transformers` | Sentence embeddings of prompts (notebook 04, later Module 2). Add it with `uv add sentence-transformers` |
| `joblib` | Saving scikit-learn models (comes with scikit-learn) |
| `tensorflow` | Optional. Notebook 04 uses PyTorch for the MLP. TensorFlow runs on the CPU only on native Windows |
| `ipykernel` | Running notebooks in the `.venv` |
| `flask` | The web app in `src/gui/app.py` (serves the page and the `/api/*` routes) |

## Warnings you can ignore

- **"You are sending unauthenticated requests to the HF Hub…"**: downloads still work. A free Hugging Face token only raises the download speed limit.
- **"cache-system uses symlinks… your machine does not support them"**: Windows-only. Downloads still work but use more disk space. To remove it, turn on **Developer Mode** in Windows Settings, or set the environment variable `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.
- **"Multiple instances of codecarbon are allowed to run at the same time"**: harmless.
- **"IProgress not found. Please update jupyter and ipywidgets"**: only affects progress bars. `uv add ipywidgets` removes it.

## Tips for accurate energy measurements

- **Close games, videos and other GPU apps** while measuring. In the pilot, two runs were disturbed by other activity and took 50–90% longer.
- **Measurements should last at least ~2 seconds.** The GPU's energy counter updates in steps, so very short runs are inaccurate (see notebook 01, §11b).
- The RTX 3070 has **8 GB** of memory. Models up to about **3 billion parameters** in fp16 fit.
- Model downloads are cached in `C:\Users\<you>\.cache\huggingface`.

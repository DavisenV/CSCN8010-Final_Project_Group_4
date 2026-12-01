# Literature Review: Energy Use of LLM Inference

**Project:** Sustainable AI: Transparency and Energy-Efficient Prompt/Context Engineering with Machine Learning
**Course:** CSCN8010 Foundations of Machine Learning Frameworks
**Status:** Draft, Week 1 (updated with pilot measurements from notebook 01; see Section 4.4)

---

## How to use this document

1. Read each source in the **Reading list** (the abstract, introduction, results and conclusion are usually enough).
2. Fill in the **"My notes"** box under each source in your own words. The "Key points" already listed were checked against the source pages, but confirm them as you read.
3. When all the notes are done, update **Section 4 (What this means for our project)**. That section justifies our feature engineering and is what the instructor will care about most.
4. Sources marked 🔲 still need reading; change them to ✅ when done.

---

## 1. Background: why this matters

AI's energy demand is growing quickly, and regulators are starting to require reporting:

- **Data center growth, water and grid strain:** see the articles cited in the project protocol:
  - The Guardian (2025). *AI boom means regulator cannot predict future water shortages in England.* https://www.theguardian.com/environment/2025/jun/17/ai-boom-environment-agency-cannot-predict-future-water-shortages-england-data-centres
  - Reuters (2025). *Trump's big bill shrinks America's energy future.* https://www.reuters.com/commentary/breakingviews/trumps-big-bill-shrinks-americas-energy-future-2025-07-09/
  - Johnson, K. (2025, Feb 21). *Crackdown on power-guzzling data centers may soon come online in California.* CalMatters. https://calmatters.org/economy/technology/2025/02/data-center-crackdown-to-protect-california-electricity-rates/
- **EU AI Act:** providers of general-purpose AI models must document the model's known or estimated energy consumption.
  > ⚠️ **To check:** the protocol says "August 2026". The obligations for general-purpose AI models started on **2 August 2025**, and most of the rest of the Act applies from **2 August 2026**. Confirm on the official EU AI Act site and cite the exact article/annex before using this in the report.

**Training vs. inference:** early research focused on the energy needed to *train* a model (a one-time cost). Newer research shows that *inference* (answering prompts) is repeated billions of times, so over a model's lifetime it can add up to as much as training or more. **Our project is about inference: the energy of a single prompt.**

---

## 2. Reading list

### Group A: Foundational papers (training energy and how to measure it)

#### A1. Strubell, Ganesh & McCallum (2019): *Energy and Policy Considerations for Deep Learning in NLP* 🔲
- **Where:** ACL 2019. https://arxiv.org/abs/1906.02243
- **Key points:**
  - One of the first papers to put a number on the energy and CO₂ cost of training NLP models.
  - Showed that a large neural architecture search could emit about as much CO₂ as several cars over their lifetimes.
  - Recommended that researchers report training time and compute used.
- **Why it matters for us:** It motivates *transparency in energy reporting*, which is Module 1 of our project.
- **My notes:**
  > _…_

#### A2. Patterson et al. (2021): *Carbon Emissions and Large Neural Network Training* 🔲
- **Where:** Google. https://arxiv.org/abs/2104.10350
- **Key points:**
  - Energy depends on **the model, the hardware (processor), the data center efficiency (PUE), and the electricity source** (energy mix).
  - Choosing efficient hardware and locations can reduce emissions dramatically.
- **Why it matters for us:** It shows that hardware matters, so hardware should be held fixed or used as a feature. It also gives the formula: energy × carbon intensity = emissions.
- **My notes:**
  > _…_

#### A3. Kaplan et al. (2020): *Scaling Laws for Neural Language Models* 🔲
- **Where:** OpenAI. https://arxiv.org/abs/2001.08361
- **Key points:**
  - A forward pass through a transformer costs roughly **2 × N FLOPs per token**, where N is the number of parameters.
- **Why it matters for us:** This is the formula we use to **generate the synthetic data**:
  `FLOPs per prompt ≈ 2 × parameters × (input tokens + output tokens)`
- **My notes:**
  > _…_

### Group B: Inference energy (the core of our project)

#### B1. Samsi et al. (2023): *From Words to Watts: Benchmarking the Energy Costs of Large Language Model Inference* 🔲
- **Where:** IEEE HPEC 2023. https://arxiv.org/abs/2310.03003
- **Key points:**
  - Measured the inference energy of different sizes of Meta's **LLaMA** model on two NVIDIA GPU generations (**V100 and A100**).
  - One of the first studies focused on inference rather than training.
- **Why it matters for us:** It shows how energy scales with **model size** and **hardware**.
- **My notes (fill in: what did energy depend on? any numbers in Joules per token?):**
  > _…_

#### B2. Luccioni, Jernite & Strubell (2024): *Power Hungry Processing: Watts Driving the Cost of AI Deployment?* 🔲
- **Where:** ACM FAccT 2024. https://arxiv.org/abs/2311.16863
- **Key points:**
  - Compared the inference energy of many models across many tasks.
  - **Generative** tasks (producing text or images) use much more energy than **classification** tasks.
  - General-purpose models use more energy than small task-specific models for the same task.
- **Why it matters for us:** It supports the idea of a **task type** feature, and the argument that a shorter or simpler request saves energy.
- **My notes:**
  > _…_

#### B3. Chung et al. (2025): *The ML.ENERGY Benchmark: Toward Automated Inference Energy Measurement and Optimization* 🔲
- **Where:** NeurIPS 2025 Datasets & Benchmarks. https://arxiv.org/abs/2505.06371
- **Leaderboard / data:** https://ml.energy/leaderboard · https://github.com/ml-energy/leaderboard
- **Key points:**
  - Benchmark of **40 generative model architectures** (LLM chat, coding, vision, image/video generation).
  - Reports **energy per whole response**, not per token, arguing that a response is the meaningful unit of work.
  - Measures GPU energy with NVIDIA's built-in energy counter (the same method we use in our pilot notebook).
- **Why it matters for us:** It is a **validation source**: we can compare our measured Joules per response against theirs.
- **My notes:**
  > _…_

#### B4. *Where Do the Joules Go?* (2026), follow-up analysis on ML.ENERGY data 🔲
- **Where:** https://arxiv.org/abs/2601.22076
- **Key points:**
  - Reports that problem-solving (reasoning) tasks use on average **~25× more energy per response** than text conversation, largely because the **outputs are much longer**.
- **Why it matters for us:** It is strong evidence that **output length** is the main driver of energy, which is the key insight for our features and our prompt recommender (ask for shorter answers → less energy).
- **My notes (fill in authors when you open it):**
  > _…_

#### B5. *From Prompts to Power: Measuring the Energy Footprint of LLM Inference* (2025) 🔲
- **Where:** https://arxiv.org/abs/2511.05597
- **Key points:** _(not yet read; fill in)_
- **Look for:** Which prompt features did they find matter? Did they build a prediction model? This may be the closest paper to our project.
- **My notes:**
  > _…_

#### B6. *TokenPowerBench: Benchmarking the Power Consumption of LLM Inference* (2025) 🔲
- **Where:** https://arxiv.org/abs/2512.03024
- **Key points:** _(not yet read; fill in)_
- **Look for:** How does energy change with input tokens vs. output tokens? Their measurement method.
- **My notes:**
  > _…_

### Group C: Tools, leaderboards and datasets

#### C1. Hugging Face AI Energy Score 🔲
- **Where:** https://huggingface.co/blog/sasha/announcing-ai-energy-score · data: https://huggingface.co/spaces/AIEnergyScore/Leaderboard/tree/main/data/energy
- **Key points:**
  - Star ratings for **166 models across 10 tasks**, measured on **NVIDIA H100** GPUs.
  - Text generation models are split into **3 size classes**.
  - The leaderboard is updated about every six months.
  - Includes `text_generation.csv` with energy results for models such as gpt2, distilgpt2, phi-2, SmolLM and gemma-2b.
- **Why it matters for us:** A downloadable dataset for **validation**. It also includes GPT-2, which we use in our pilot.

#### C2. Epoch AI: Data on AI Models 🔲
- **Where:** https://epoch.ai/data/ai-models-documentation (CSV, CC-BY license)
- **Key points:**
  - Thousands of ML models with **parameters, training compute (FLOP), dataset size, hardware and cost**.
  - The "Notable models" subset is recommended for analysis.
- **Why it matters for us:** It supplies realistic values for the GUI inputs (**layers / training time / FLOPs**) and for the synthetic data generator.

#### C3. Measurement tools: NVIDIA NVML and CodeCarbon 🔲
- **NVML** (`nvidia-ml-py` package): reads the GPU's built-in energy counter. Accurate for GPU energy. Used in our pilot.
- **CodeCarbon** (https://codecarbon.io): estimates the energy of CPU + GPU + RAM and converts it to CO₂ using the local grid's carbon intensity. Good for whole-run totals and for the "transparency report" side of the project.
- **What we found when comparing them (notebook 01, same 20-prompt run):**

  | | NVML | CodeCarbon |
  |---|---|---|
  | GPU energy | 2.996 × 10⁻⁴ kWh | 2.384 × 10⁻⁴ kWh (**~20% lower**) |
  | Covers | GPU only | GPU + CPU + RAM, plus CO₂ |
  | Time resolution | Counter updates every **100 ms** (measured, notebook 01 §11b) | Samples power every 1 s |
  | Best for | **Per-prompt** GPU energy | **Whole-run** totals and CO₂ reporting |

  - CodeCarbon's GPU figure is lower because sampling once per second misses short bursts of work.
  - For a small model, the GPU was only **~45%** of the computer's energy (CPU ~35%, RAM ~20%). A GPU-only number therefore **under-reports** the real total by about half. This is worth stating in the transparency report.
- **Validation of our NVML method (notebook 01, §11c):** we measured the same work with the counter (read before and after) and, independently, by sampling the power reading every 20 ms:

  | Workload | Counter (before/after) | Power sampling | Ratio |
  |---|---|---|---|
  | Idle, 3 s | 24 W avg | 24–25 W avg | 1.0× |
  | GPT-2, 5 × 256 tokens | 47–51 W avg | 46–47 W avg | 0.9–1.0× |
  | Heavy matrix work, ~2.3 s | 414 J | 317–321 J | 0.8× |

  - The two methods agree within ~10% for our workload. For short heavy bursts, power sampling under-counts because the power reading is smoothed and lags behind.
  - **Pitfall:** reading the counter in a tight loop (thousands of times per second) made it report only ~30 J for work that used ~400 J. Read it only before and after a measurement.
- **My notes:**
  > _…_

### Group D: Prompt datasets (inputs we will run)

| Dataset | What it is | Link |
|---|---|---|
| Stanford Alpaca | 52k instructions + answers | https://huggingface.co/datasets/tatsu-lab/alpaca |
| Databricks Dolly 15k | 15k human-written instructions, labelled by **task category** (QA, summarization, brainstorming…) | https://huggingface.co/datasets/databricks/databricks-dolly-15k |

> Dolly's category labels can be used directly as our **task type** feature.

---

## 3. Summary table

| # | Source | Year | Focus | Measured or estimated? | Use in our project |
|---|---|---|---|---|---|
| A1 | Strubell et al. | 2019 | Training energy/CO₂ | Estimated | Motivation |
| A2 | Patterson et al. | 2021 | Training carbon factors | Estimated + reported | Hardware/location factors |
| A3 | Kaplan et al. | 2020 | Scaling laws | Theory | FLOPs formula → synthetic data |
| B1 | Samsi et al. | 2023 | LLaMA inference energy | Measured | Model size / hardware effect |
| B2 | Luccioni et al. | 2024 | Energy by task type | Measured | Task-type feature |
| B3 | ML.ENERGY | 2025 | Energy per response | Measured | Validation data, method |
| B4 | Where Do the Joules Go? | 2026 | Energy by task | Measured | Output length = main driver |
| B5 | From Prompts to Power | 2025 | _fill in_ | _fill in_ | _fill in_ |
| B6 | TokenPowerBench | 2025 | _fill in_ | _fill in_ | _fill in_ |

---

## 4. What this means for our project (synthesis)

> Draft: update after reading.

### 4.1 What drives the energy of one prompt
From the literature so far, the energy of a single LLM response depends mainly on:

1. **Model size** (parameters / layers): bigger model → more FLOPs per token (A3, B1).
2. **Number of output tokens**: each generated token needs a full pass through the model, so long answers cost the most (B3, B4). **Confirmed by our pilot:** correlation with energy = 0.95 (Section 4.4).
3. **Number of input tokens**: the prompt is processed once, in parallel, so it usually costs less per token than output does. **Our pilot:** correlation with energy = only 0.24 for short prompts (6–45 tokens). Still to check with longer prompts in notebook 02 and in B5/B6.
4. **Hardware**: GPU type and efficiency (A2, B1).
5. **Task type**: generation vs. classification, reasoning vs. chat (B2, B4).

### 4.2 Note on the protocol's input features
The protocol's GUI asks for **number of layers, training time, and FLOPs/hour**.
- **Layers** and **FLOPs** are supported by the literature (model size → compute → energy).
- **Training time** affects the one-time *training* energy, but **not the energy of a single prompt**. We keep it as an input because the protocol requires it, but we will report it as a *model-level transparency* figure (amortized training energy) rather than as a driver of per-prompt energy.
- We **add prompt-level features** (token counts, complexity, task type) because the literature shows these drive per-prompt energy, and because the protocol's NLP module already calls for a token count and a complexity score.

### 4.3 Gap our project fills
Existing benchmarks *measure* energy per model or per task, but ordinary users get no **prediction before running a prompt**, and no **suggestion for a cheaper prompt**. Our project fills that gap: it predicts energy from prompt features and recommends a lower-energy alternative.

### 4.4 Our own pilot measurements (notebook 01)

**Setup:** GPT-2 (124 M parameters, 12 layers, fp16) on an NVIDIA RTX 3070, 20 hand-written prompts across 7 task types, 3 repeats each (60 runs), greedy decoding, GPU energy read from the NVML counter.

| Measurement | Result |
|---|---|
| Idle GPU power | 22.3 W |
| Average power while generating | 44 W |
| Energy per output token | ≈ 0.34 J (median); linear fit ≈ 0.39 J/token |
| Typical energy per prompt | 42 J (median) = 1.2 × 10⁻⁵ kWh |
| Correlation with energy: output tokens / input tokens | **0.95 / 0.24** |
| Idle baseline as a share of total energy | ≈ 48% |
| Repeat variation (CV) | ~25% for ~0.25 s runs; ~9% for 1–2 s runs |
| CO₂ for the 20-prompt run (CodeCarbon, whole computer) | 0.039 g CO₂eq (5.3 × 10⁻⁴ kWh at ~74 g CO₂/kWh) |

**How this connects to the literature**
- **Output length dominates** (agrees with B3, B4). Prompt 6 is a clear example: allowed 256 tokens, the model stopped after 44 and used 13 J instead of ~88 J. Energy follows what the model *actually generates*. This directly supports the prompt recommender (Section 4.3): a prompt that leads to a shorter answer saves energy.
- **Small models leave the GPU mostly idle.** GPT-2 drew only ~44 W of the RTX 3070's ~220 W, and about half the energy was the idle baseline. Per-token energy should rise with model size (A3, B1); notebook 02 will test this with 2–3 model sizes.
- **Measurement method matters** (C3). We validated our method against independent power sampling (agreement within ~10%). Short runs are noisy because the GPU energy counter updates only every 100 ms, so runs should last at least ~2 s. NVML and CodeCarbon disagree by ~20% on GPU energy, and the GPU is only about half of total computer energy, so the report should say clearly *what* is being measured.
- **Unusual runs happen.** Two of 60 runs took ~50–90% longer than their repeats, probably because of other activity on the computer. These are real examples for the anomaly detection module.

**Implications for feature engineering**
- Most important feature: **output tokens**. It isn't known before the prompt runs, so the predictor needs to **estimate the expected output length** from the prompt (task type, wording such as "in one sentence" vs. "in detail", requested length).
- Keep **input tokens**, **task type**, and **model size (parameters / layers)** as features.
- Record **idle power** and **hardware** so we can report both total and active energy.

---

## 5. References (APA, to finalize)

- Chung, J.-W., et al. (2025). *The ML.ENERGY Benchmark: Toward automated inference energy measurement and optimization.* NeurIPS 2025 Datasets & Benchmarks. https://arxiv.org/abs/2505.06371
- Kaplan, J., et al. (2020). *Scaling laws for neural language models.* arXiv:2001.08361.
- Luccioni, A. S., Jernite, Y., & Strubell, E. (2024). *Power hungry processing: Watts driving the cost of AI deployment?* ACM FAccT 2024. arXiv:2311.16863.
- Patterson, D., et al. (2021). *Carbon emissions and large neural network training.* arXiv:2104.10350.
- Samsi, S., et al. (2023). *From words to watts: Benchmarking the energy costs of large language model inference.* IEEE HPEC 2023. arXiv:2310.03003.
- Strubell, E., Ganesh, A., & McCallum, A. (2019). *Energy and policy considerations for deep learning in NLP.* ACL 2019. arXiv:1906.02243.
- _Add B4, B5, B6 and the C sources once their authors are confirmed._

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
- **EU AI Act:** providers of general-purpose AI (GPAI) models must keep technical documentation that includes the model's **known or estimated energy consumption** (Article 53 and Annex XI). If the energy use is unknown, it may be estimated from the computing resources used. This is exactly the kind of estimate our project produces.
  - **Dates** (which explain the protocol's "August 2026"):
    - **2 August 2025:** GPAI obligations started to apply.
    - **2 August 2026:** the European Commission's AI Office started **enforcing** them (information requests, model evaluations, fines up to €15 million or 3% of worldwide turnover).
    - **2 August 2027:** deadline for GPAI models already on the market before 2 August 2025.
  - **Sources:** EU AI Act Service Desk, Annex XI (https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-11) and Article 53 (https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-53); European Commission, *General-purpose AI obligations under the AI Act* (https://digital-strategy.ec.europa.eu/en/factpages/general-purpose-ai-obligations-under-ai-act); AI Act Service Desk FAQ on enforcement powers (https://ai-act-service-desk.ec.europa.eu/en/ai-act/faq/commissions-enforcement-powers-related-ai-act-obligations-providers-most-advanced-models).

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

#### B4. Chung, Wu, Ma & Chowdhury (2026): *Where Do the Joules Go? Diagnosing Inference Energy Consumption* 🔲
- **Where:** arXiv, January 2026. https://arxiv.org/abs/2601.22076 (same group as ML.ENERGY, B3; released with ML.ENERGY Leaderboard v3.0)
- **Setup:** 46 models, 7 tasks, 1,858 configurations, on NVIDIA H100 and B200 GPUs, served with vLLM. GPU energy measured with Zeus (the ML.ENERGY tool).
- **Key points:**
  - **Task type changes energy by up to 25×.** Problem solving (reasoning on) used on average **25× more energy per response** than text conversation. This came from **~10× more output tokens**, plus higher energy per token: long outputs fill GPU memory, which limits batch size.
  - **"Static power wastage":** a GPU draws a fixed baseline power the whole time it's on. If it is under-used (small batches, or waiting for the CPU), that baseline is spent while little work gets done, so the energy per token rises. Differences in GPU utilization alone caused **3–5×** energy differences.
  - **Batch size:** larger batches can cut energy per token **3–5×**, at the cost of higher latency.
  - **Model size:** for dense models, energy per token rises with parameter count. Mixture-of-Experts models use much less than dense models of the same total size, so *active* parameters matter.
- **Why it matters for us:**
  - Output length is the main driver, and task type acts mostly *through* output length. Both are key features, and they are the reason the "Improve" button can save energy.
  - It explains our pilot: GPT-2 left the RTX 3070 mostly idle, so about half of each prompt's energy was the idle baseline (static power wastage).
- **My notes:**
  > _…_

#### B5. Caravaca, Cuevas & Cuevas (2025): *From Prompts to Power: Measuring the Energy Footprint of LLM Inference* 🔲
- **Where:** arXiv, November 2025. https://arxiv.org/abs/2511.05597
- **Setup:** over **32,500 measurements** (almost 1 million prompts), **155 model architectures** (55 base models plus modified versions), **21 GPU configurations** (V100, T4, L4, A100, H100) on Google Cloud, served with vLLM. GPU-only energy measured with **CodeCarbon (NVML)**. Prompts were a grid of input × output lengths below 1,000 tokens.
- **Key points:**
  - **Input and output tokens both increase energy roughly linearly, but output matters much more.** On an A100, a prompt with 100 input / 900 output tokens used **11×** the energy of 100/100, while 900 input / 100 output used only **2.2×**.
  - **Parameter count alone is a weak predictor** (linear regression on parameters alone: R² = 0.49). Models of similar size can differ by up to an order of magnitude. Energy grows **linearly with the number of layers** and roughly **quadratically with the hidden size** (model dimension).
  - **Batch size has a large effect:** one prompt at a time is inefficient; batching spreads the cost.
  - **They built a prediction model.** Features: model architecture (parameters, layers, hidden size, attention heads…), hardware (GPU type, number of GPUs, memory bandwidth…) and usage (input tokens, output tokens, batch size). They compared 6 regressors. **Random Forest was best** (R² = 0.97, MAPE ≈ 8% in cross-validation; MAPE ≈ 10% on a held-out model, Qwen2.5-14B). Linear regression was poor (MAPE > 150%).
  - Turned into a **browser extension** ("Carbon AI Extension" for Chrome) that estimates the energy of ChatGPT, Gemini and DeepSeek conversations.
- **Why it matters for us:** this is the **closest existing work to our project**, and it supports our design:
  - It confirms that output tokens matter most and that Random Forest is a strong model choice. The protocol suggests Random Forest, and linear regression makes a good baseline to beat.
  - **Key difference:** their model uses the **actual output length**, known only *after* the answer is generated (their extension counts the tokens of the reply). Our tool predicts energy **before** the prompt runs, so it has to **estimate the output length from the prompt**. On top of that, our tool **recommends a cheaper prompt**, which B5 doesn't do.
  - Their GPU-only measurement is justified by a study finding CPU, RAM and disk at only ~12% of the total. In our single-prompt, small-model pilot, CPU and RAM were ~55%, because the GPU was barely busy. Worth discussing in the report.
- **My notes:**
  > _…_

#### B6. Niu, Zhang, Li, Zhao, Wang, Wang & Chen (2025 on arXiv; AAAI 2026): *TokenPowerBench: Benchmarking the Power Consumption of LLM Inference* 🔲
- **Where:** AAAI 2026 (main track). https://arxiv.org/abs/2512.03024
- **Setup:** an open-source benchmark tool. Tested on 8 nodes × 4 H100 GPUs with the Llama 3, Mistral, Qwen and Falcon families (1B up to 405B parameters), prompts from **Alpaca** and LongBench, and 4 inference engines (Hugging Face Transformers, DeepSpeed, TensorRT-LLM, vLLM).
- **Key points:**
  - Splits energy into the two phases of generation: **prefill** (reading the prompt) and **decode** (generating each new token). Measures at three levels: GPU only, whole node, and wall plug.
  - **Energy per token rises faster than parameter count** within a model family; the authors attribute this to extra memory traffic in larger models.
  - **Longer prompts cost more:** the prefill must process every input token. For Llama 3 70B, going from 2K to 10K input tokens raised energy per token about **3×**.
  - **Batch size:** larger batches lower energy per token, with a 2–3× spread between batch 32 and 1024.
  - **Software matters:** the inference engine changes energy per token. vLLM and TensorRT-LLM use less per token than plain Hugging Face Transformers (which we use).
  - FP8 quantization cut energy per token by about **30%** for Llama 3 405B.
- **Why it matters for us:**
  - Input length matters more for **long** prompts. Our Dolly prompts are mostly short (median ~70 characters), which fits our pilot's weak input-token correlation, but we should still keep input tokens as a feature.
  - Our numbers are specific to our setup (one RTX 3070, Hugging Face Transformers, one prompt at a time) and **should not be compared directly** with cloud batch numbers. The report should state this scope.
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
| B4 | Chung et al. (Where Do the Joules Go?) | 2026 | Why energy differs (task, batch, utilization) | Measured (H100/B200) | Output length = main driver; explains idle-baseline waste |
| B5 | Caravaca et al. (From Prompts to Power) | 2025 | Per-prompt energy + **prediction model** | Measured (21 GPU configs) | Closest work: Random Forest best; uses actual output length |
| B6 | Niu et al. (TokenPowerBench) | 2025 | Benchmark tool; prefill vs decode | Measured (H100 cluster) | Long inputs matter; results depend on engine and batch size |

---

## 4. What this means for our project (synthesis)

> Draft: update after reading.

### 4.1 What drives the energy of one prompt
From the literature so far, the energy of a single LLM response depends mainly on:

1. **Model size** (parameters / layers / hidden size): bigger model → more FLOPs per token (A3, B1). But parameter count alone is a weak predictor (R² = 0.49 in B5). Energy grows linearly with **layers** and roughly quadratically with **hidden size** (B5), and faster than parameter count within a family (B6).
2. **Number of output tokens**: each generated token needs a full pass through the model, so long answers cost the most (B3, B4, B5: 9× more output tokens → 11× energy, vs. 2.2× for 9× more input). **Confirmed by our pilot:** correlation with energy = 0.95 (Section 4.4).
3. **Number of input tokens**: the prompt is processed once, in parallel, so it costs less per token than output does (B5). It matters more for **long** prompts (B6: 3× energy per token from 2K to 10K input tokens). **Our pilot:** correlation = only 0.24 for short prompts (6–45 tokens).
4. **Hardware and software**: GPU type and number of GPUs (A2, B1, B5), and the inference engine (B6).
5. **How busy the GPU is (batch size / utilization)**: a GPU working on one prompt at a time is under-used and wastes its baseline power (B4: 3–5×; B5; B6: 2–3×). Our tool, like a single user's chat, runs **one prompt at a time**, so we hold this fixed and state it as part of our scope.
6. **Task type**: generation vs. classification, reasoning vs. chat (B2, B4: up to 25×). This works mostly **through output length**: some tasks produce much longer answers.

### 4.2 Note on the protocol's input features
The protocol's GUI asks for **number of layers, training time, and FLOPs/hour**.
- **Layers** and **FLOPs** are supported by the literature (model size → compute → energy).
- **Training time** affects the one-time *training* energy, but **not the energy of a single prompt**. We keep it as an input because the protocol requires it, but we will report it as a *model-level transparency* figure (amortized training energy) rather than as a driver of per-prompt energy.
- We **add prompt-level features** (token counts, complexity, task type) because the literature shows these drive per-prompt energy, and because the protocol's NLP module already calls for a token count and a complexity score.

### 4.3 Gap our project fills
Existing benchmarks (B3, B4, B6) *measure* energy per model or per task. The closest work, B5, also *predicts* per-prompt energy, but from the **actual** input and output lengths, which are only known **after** the answer is generated. So users get no **estimate before running a prompt**, and no **suggestion for a cheaper prompt**.

Our project fills both gaps:
1. **Module 1 (energy transparency):** predict a prompt's energy *before* it runs. This means estimating the answer's length from the prompt itself (task type, wording such as "briefly" vs. "in detail").
2. **Module 2 (the "Improve" button):** recommend a rewritten prompt that gets an equivalent answer for less energy. Since output length is the main driver (B4, B5, our pilot), the main lever is prompts that lead to **shorter, focused answers**. Notebook 02 measures this directly with "concise" versions of Dolly prompts.

**Design choices supported by the literature**
- **Model choice:** Random Forest performed best in B5 (R² 0.97, MAPE ≈ 8–10%), and linear regression was poor. We use linear regression as the baseline, then Random Forest and an MLP (as the protocol requires).
- **Evaluation:** report R², RMSE, MAE and **MAPE** like B5, so the results can be compared. Also test on a **held-out model** (B5 held out Qwen2.5-14B; we can hold out one of our three Qwen sizes).
- **Model features:** layers, hidden size and parameters, not parameters alone (B5).
- **Scope (state it in the report):** one consumer GPU (RTX 3070), Hugging Face Transformers, one prompt at a time, short-to-medium prompts. Absolute numbers will differ from cloud batch serving (B4, B5, B6). The method carries over, but the exact numbers don't.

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

### 4.5 Main dataset results (notebook 02)

**Setup:** 320 Dolly 15k prompts (40 per category) + 117 "concise" versions, run on Qwen2.5 0.5B / 1.5B / 3B (bf16) on the RTX 3070: **1,311 measurements**, each lasting at least 2 s, with the energy counter read before and after.

| Model | Params | Layers | Energy per output token | Energy per input token | Avg power |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 494 M | 24 | 1.13 J | 0.017 J | 51 W |
| Qwen2.5-1.5B | 1,544 M | 28 | 2.68 J | 0.028 J | 104 W |
| Qwen2.5-3B | 3,086 M | 36 | 4.13 J | 0.051 J | 126 W |

**How this connects to the literature**
- **Output length dominates even more than in B5:** within each model, corr(energy, output tokens) = 0.998–1.000, and an output token costs 66–97× an input token (B5 saw 9× more output → 11× energy vs. 2.2× for input).
- **Energy per token rises with model size, but sub-linearly:** 6.2× parameters → 3.7× energy per token. B6 found the opposite (super-linear) on fully loaded H100s. In our one-prompt-at-a-time setup, small models leave the GPU partly idle (51 W vs 126 W), so their baseline power is a bigger share. This is B4's "static power wastage". It is an example of why results depend on the setup (Section 4.3, scope).
- **Task type acts through answer length** (B2, B4): creative writing, general Q&A and brainstorming have the longest answers and highest energy.
- **Module 2 evidence:** adding *"Please answer as briefly as possible, in one or two sentences."* cut energy by a median of 77–86% per model (81% of total over 351 pairs). It **backfired in 40 pairs**, where the original answer was already short (median 24 tokens), often a refusal from the small models. The recommender should therefore only suggest a rewrite when the predicted answer is long.
- **Transparency:** collecting the dataset used ≈ 0.2 kWh of GPU energy (≈ 15 g CO₂).

**Implications for feature engineering (updated)**
- Most important feature: **output tokens**. It isn't known before the prompt runs, so the predictor needs to **estimate the expected output length** from the prompt (task type, wording such as "in one sentence" vs. "in detail", requested length).
- Keep **input tokens**, **task type**, and **model size (parameters / layers)** as features.
- Record **idle power** and **hardware** so we can report both total and active energy.

---

## 5. References (APA, to finalize)

- Caravaca, F., Cuevas, Á., & Cuevas, R. (2025). *From prompts to power: Measuring the energy footprint of LLM inference.* arXiv:2511.05597. https://arxiv.org/abs/2511.05597
- Chung, J.-W., et al. (2025). *The ML.ENERGY Benchmark: Toward automated inference energy measurement and optimization.* NeurIPS 2025 Datasets & Benchmarks. https://arxiv.org/abs/2505.06371
- Chung, J.-W., Wu, R., Ma, J. J., & Chowdhury, M. (2026). *Where do the joules go? Diagnosing inference energy consumption.* arXiv:2601.22076. https://arxiv.org/abs/2601.22076
- European Commission. (n.d.). *General-purpose AI obligations under the AI Act.* https://digital-strategy.ec.europa.eu/en/factpages/general-purpose-ai-obligations-under-ai-act
- Kaplan, J., et al. (2020). *Scaling laws for neural language models.* arXiv:2001.08361.
- Luccioni, A. S., Jernite, Y., & Strubell, E. (2024). *Power hungry processing: Watts driving the cost of AI deployment?* ACM FAccT 2024. arXiv:2311.16863.
- Patterson, D., et al. (2021). *Carbon emissions and large neural network training.* arXiv:2104.10350.
- Samsi, S., et al. (2023). *From words to watts: Benchmarking the energy costs of large language model inference.* IEEE HPEC 2023. arXiv:2310.03003.
- Strubell, E., Ganesh, A., & McCallum, A. (2019). *Energy and policy considerations for deep learning in NLP.* ACL 2019. arXiv:1906.02243.
- Niu, C., Zhang, W., Li, J., Zhao, Y., Wang, T., Wang, X., & Chen, Y. (2026). *TokenPowerBench: Benchmarking the power consumption of LLM inference.* AAAI 2026. arXiv:2512.03024. https://arxiv.org/abs/2512.03024
- _To add: C1 (AI Energy Score), C2 (Epoch AI), C3 (CodeCarbon), D (Alpaca, Dolly 15k), and the Week 2 tools (e.g. sentence-transformers)._

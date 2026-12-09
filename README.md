# Rhythm-Aware Selective State-Space Models for Hours-Long EEG

> **Matching SSM kernel spectra to brain rhythms for sleep staging and seizure detection**

![Python 3.10](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?logo=pytorch)
![License: MIT](https://img.shields.io/badge/License-MIT-green)
![Status: Research](https://img.shields.io/badge/Status-Research-yellow)

**Institution:** NIT Jamshedpur · CS1503 · Problem 13 (EEG, long recordings)  
**Target venues:** NeurIPS · ICLR · IEEE JBHI · IEEE TNSRE · ML4H · CHIL  
**Target paper length:** 8–9 pages

---

## Table of Contents

1. [Overview](#1-overview)
2. [Motivation](#2-motivation)
3. [Core Idea](#3-core-idea)
4. [Research Questions & Hypotheses](#4-research-questions--hypotheses)
5. [Mathematical Core](#5-mathematical-core)
6. [Method: Rhythm-Aware Initialisation](#6-method-rhythm-aware-initialisation)
7. [Model Architecture](#7-model-architecture)
8. [Datasets](#8-datasets)
9. [Preprocessing Pipeline](#9-preprocessing-pipeline)
10. [Experimental Design](#10-experimental-design)
11. [Baselines](#11-baselines)
12. [Evaluation Protocol & Metrics](#12-evaluation-protocol--metrics)
13. [Ablations & Analysis Plots](#13-ablations--analysis-plots)
14. [Compute Plan](#14-compute-plan)
15. [Repository Structure](#15-repository-structure)
16. [Setup & Installation](#16-setup--installation)
17. [Usage](#17-usage)
18. [Results](#18-results)
19. [Risks & Mitigations](#19-risks--mitigations)
20. [Suggested Timeline](#20-suggested-timeline)
21. [References](#21-references)

---

## 1. Overview

Sleep staging and seizure monitoring both require reasoning over **minutes to hours** of EEG. A single night of polysomnography at 100 Hz produces roughly **2.9 million samples per channel**. Quadratic self-attention handles this poorly. **Selective state-space models (SSMs)** such as Mamba scale **linearly** in sequence length, making them a natural fit.

This project asks a sharper question than *"does Mamba work on EEG?"*:

> An SSM's linear kernel is a **sum of damped oscillations**. EEG rhythms (delta, theta, alpha, sleep spindles) are also damped oscillations. Can we **place the SSM's poles directly on EEG frequency bands** and gain accuracy, data efficiency, and interpretability?

The work has three parts:

| Part | Description |
|------|-------------|
| **Analysis** | Treat each SSM kernel as a filter bank, derive its frequency response, and measure where S4D/Mamba defaults actually place their poles relative to physiological bands |
| **Method** | Initialise the state matrix `A` so its poles cover **0.5–45 Hz** with bandwidths matching EEG bands, while keeping Mamba's input-dependent selectivity |
| **Evaluation** | Test on full-night sleep recordings (Sleep-EDF, SHHS) and multi-hour seizure recordings (CHB-MIT), with emphasis on long-context accuracy and data efficiency |

> **Core contribution:** the kernel-spectrum analysis and physiological initialisation. "Mamba applied to EEG" alone is not.

---

## 2. Motivation

| Challenge | Why it matters | How this project addresses it |
|-----------|---------------|-------------------------------|
| Very long sequences | Sleep stage depends on context across many 30 s epochs; seizures evolve over minutes | Linear-time SSM backbone |
| Quadratic attention cost | Memory and time blow up at millions of samples | SSM recurrence and convolution view |
| Generic SSM initialisation | S4D/Mamba defaults target generic long-range tasks, not 0.5–45 Hz neural rhythms | Physiology-aware pole placement |
| Label scarcity | Clinical annotation is expensive | A better prior should give better data efficiency |
| Hard stages and transitions | N1 and stage transitions limit current accuracy | Selective Δ acts as an adaptive time-warp |

> **Note:** Overall sleep-staging accuracy is near ceiling (Cohen's κ ≈ 0.8). The realistic win is in **data efficiency**, **N1 F1**, and **transition performance**, not headline accuracy.

---

## 3. Core Idea

```
EEG (long)         Input-dependent Δ_t           Bank of damped resonators
x(t) ──────────►  Δ_t = softplus(Linear(x_t)) ──► modes (α_k, ω_k) placed on EEG bands
                                                     │
       delta   theta   alpha   sigma   beta   gamma  │
      0.5–4    4–8    8–13   11–16   13–30  30–45   │   K(t) = Σ_k c_k · exp((–α_k + iω_k) t)
        ▲        ▲      ▲       ▲       ▲      ▲     │
        └────────┴──────┴───────┴───────┴──────┴──  each mode = one resonant filter
                                                     │
                                    Classification head
                                (sleep stage / seizure vs. background)
```

The key insight is that physiological EEG rhythms and SSM kernels are both sums of damped oscillators — aligning their poles should give the model a head start on the task.

---

## 4. Research Questions & Hypotheses

**RQ1 (analysis):** Where do default S4D and Mamba poles sit in physical frequency, and what fraction falls in physiologically relevant bands at a given sampling rate?

**RQ2 (method):** Does placing poles on EEG bands improve accuracy over default initialisation, especially in the low-data regime?

**RQ3 (selectivity):** Does learned Δ_t behave like a gate — lengthening memory in stable sleep and shortening it at transitions or seizure onset?

**RQ4 (robustness):** Does the physiological prior transfer across datasets (Sleep-EDF → SHHS/MASS) and tasks (sleep → seizure)?

| ID | Hypothesis | Test |
|----|-----------|------|
| H1 | Default S4D-Lin/Inv and Mamba (S4D-Real) place few modes in 0.5–45 Hz at typical EEG sampling rates | Pole-placement analysis (§5.1) |
| H2 | Band-aware init beats default init at equal parameters, with larger gains at small training-set sizes | Accuracy vs. number of training nights |
| H3 | Learned Δ_t is smaller (longer memory) in stable stages (N2, N3, REM) and larger near transitions | Δ_t statistics aligned to hypnogram |
| H4 | Gains concentrate on N1 and transition epochs | Per-stage F1, transition-window accuracy |
| H5 | Accuracy improves with context length, with the physiological init benefiting more | Accuracy vs. context length |

---

## 5. Mathematical Core

### 5.0 Setup

A diagonal continuous-time SSM:

```
h'(t) = A h(t) + B x(t),    y(t) = C h(t),    A = diag(–α_k + i ω_k)
```

Its impulse response is a bank of damped oscillators:

```
K(t) = Σ_k c_k · exp((–α_k + i ω_k) t)
```

where `α_k > 0` is the decay rate (1/s) and `ω_k` is the angular frequency (rad/s).

---

### 5.1 Frequency Response and Pole Placement

Taking the Fourier transform:

```
K̂(ω) = Σ_k c_k / (iω + α_k – iω_k)
```

Each term is a **resonant filter** with:
- **Centre frequency:** `f_k = ω_k / 2π` Hz
- **Half-power bandwidth:** `α_k / π` Hz
- **Quality factor:** `Q_k = ω_k / (2 α_k)`

**How default initialisations place poles:**

| Init | Definition (index n, size N) | Behaviour |
|------|------------------------------|-----------|
| **S4D-Real** (Mamba default) | `A_n = –(n+1)`, purely real | No oscillation; each mode is a low-pass filter. Oscillatory structure must come from Δ, conv1d, and gating |
| **S4D-Lin** | `A_n = –½ + iπn` | Centres linearly spaced in frequency, all with the same decay `½` |
| **S4D-Inv** | `A_n = –½ + i(N/π)(N/(2n+1) – 1)` | Harmonic-like spacing, denser at low frequency |

**Converting to Hz.** If the discrete step is Δ and the sampling rate is `f_s`, a continuous-time mode at `ω_k` appears at:

```
f_k [Hz] = (ω_k / 2π) · Δ · f_s
```

For S4D-Lin: `f_n = (n/2) · Δ · f_s`. Example at `f_s = 100 Hz`:
- Δ = 0.01 → `f_n = 0.5n Hz`; 64 state dims (32 complex modes) cover only 0–15.5 Hz
- Δ = 0.1 → only modes `n ≤ 10` are below Nyquist; the rest **alias**

The analysis script will report, for each init, `f_s ∈ {100, 125, 256} Hz`, and the Mamba Δ range `[0.001, 0.1]`:
- Fraction of modes inside each EEG band
- Fraction above Nyquist (aliased)
- Fraction below 0.5 Hz (DC/drift)
- Plot of `|K̂(f)|` summed over modes

---

### 5.2 Discretisation and Aliasing

Zero-order hold maps continuous poles to discrete poles:

```
Ā_k = exp(Δ(–α_k + i ω_k)),    |Ā_k| = exp(–α_k Δ),    arg Ā_k = ω_k Δ
```

- **Aliasing condition:** `ω_k Δ < π` (i.e. `f_k < f_s / 2`). Modes violating this fold back into the band.
- **Effective memory length:** amplitude decays by `1/e` after `1/α_k` seconds.

**Design tension:** A resonance with half-power bandwidth Δf has memory of roughly `1/(π Δf)`. A band-matched alpha mode (5 Hz wide) forgets in tens of milliseconds — far shorter than the minutes of context we need. Long memory therefore requires **narrow-Q modes**, **multi-timescale modes**, or **selective Δ_t**. Quantifying this bandwidth–memory trade-off is part of the analysis.

---

### 5.3 Selectivity as an Adaptive Time-Warp

Mamba makes the step size input-dependent:

```
Δ_t = softplus(W_Δ x_t + b_Δ),    Ā_t = exp(Δ_t A),    B̄_t ≈ Δ_t B_t
```

| Δ_t value | Behaviour | Interpretation |
|-----------|-----------|----------------|
| **Small** | `Ā_t ≈ I` — state barely decays, input barely written | Long memory, stable stage (N2, N3, REM) |
| **Large** | `Ā_t → 0` — state forgets, current input dominates | Short memory, transition or seizure onset |

Effective memory becomes input-dependent: `1 / (α_k Δ_t)`. With the rhythm-aware init, Δ_t also **scales centre frequencies** (`f_k Δ_t f_s`), so selectivity is a controlled time-warp of the filter bank. H3 tests whether the trained Δ_t actually behaves this way.

---

## 6. Method: Rhythm-Aware Initialisation

### 6.1 EEG Band Table

| Band | Range (Hz) | Physiological role |
|------|-----------|-------------------|
| Slow oscillation | 0.5–1 | N3 / slow-wave sleep |
| Delta | 0.5–4 | N3, deep sleep |
| Theta | 4–8 | N1, REM, drowsiness |
| Alpha | 8–13 | Relaxed wake, eyes closed |
| Sigma (spindles) | 11–16 | N2 hallmark |
| Beta | 13–30 | Active wake, arousal |
| Gamma (low) | 30–45 | Fast activity; upper limit set by line noise |

### 6.2 Mode Allocation

Choose `K = N/2` complex modes (conjugate pairs give real outputs). Example allocation for N = 64, K = 32:

| Slow osc. | Delta | Theta | Alpha | Sigma | Beta | Gamma |
|:---------:|:-----:|:-----:|:-----:|:-----:|:----:|:-----:|
| 3 | 6 | 4 | 4 | 4 | 7 | 4 |

Within a band, place centres **log-spaced** (or uniformly for narrow bands). The allocation is a hyperparameter and is ablated.

### 6.3 Decay Matching

Set `α_k` from the band's width so the resonance covers it:

```
α_k = π · BW_band · κ
```

- `κ = 1` matches the half-power width to the band
- `κ < 1` gives sharper, longer-memory modes

Work in **physical units** (Hz, seconds) and set the base step `Δ_0 = 1/f_s`, so poles sit where intended before selectivity scales them.

### 6.4 Variants to Compare

| Variant | Description |
|---------|-------------|
| **Default-Real** | Mamba S4D-Real init |
| **Default-Lin / Inv** | S4D-Lin and S4D-Inv |
| **Band-Fixed** | Band-placed poles, `A` frozen |
| **Band-Init** *(main)* | Band-placed poles, `A` trainable |
| **Band-Init + Reg** | Trainable `A` with a penalty keeping poles near [0.5, 45] Hz |
| **Band-Init, shuffled** | Same pole statistics at random frequencies *(control: physiology vs. oscillatory poles?)* |
| **Multi-Q** | Several Q values per band for multi-timescale memory |

> The **shuffled/random-frequency control** is the most important ablation — it separates "oscillatory initialisation helps" from "*EEG-matched* initialisation helps".

---

## 7. Model Architecture

```
Raw EEG epoch stream  (C channels, f_s Hz)
         │
  Per-epoch / per-window normalisation
         │
  Patch / conv stem  (local feature extractor, stride s)
         │
  ┌────────────────────────────────┐
  │  N_layers × Selective SSM Block │  ← Mamba block with Band-Init A
  │    · in-projection + conv1d    │
  │    · selective scan (Δ_t,B_t,C_t)│
  │    · gating + out-projection   │
  │    · residual + LayerNorm      │
  └────────────────────────────────┘
         │
  Task Head
    · Sleep:   per-epoch 5-class (W, N1, N2, N3, REM) over 30 s epochs
    · Seizure: per-window binary label with event post-processing
```

**Implementation notes:**
- **Framework:** PyTorch with the [`mamba-ssm`](https://github.com/state-spaces/mamba) library
- Complex-valued `A` variants may need a pure-PyTorch S4D-style path or a Mamba-2/complex fork (the stock kernel assumes real `A`)
- **Parameter counts are matched** across all variants so comparisons are fair
- Sleep models see long context (many consecutive epochs); seizure models process multi-minute windows or full-record streams

---

## 8. Datasets

| Dataset | Task | Size | Access |
|---------|------|------|--------|
| **Sleep-EDF Expanded** | Primary sleep benchmark | 197 PSG nights; Fpz-Cz and Pz-Oz EEG. Start with **Sleep Cassette** (153 nights) | [physionet.org](https://physionet.org/content/sleep-edfx) |
| **SHHS (via NSRR)** | Large-scale sleep; data-efficiency curves | ~5800 nights; use a **~1000-night subset** | Data-use request (~1–2 weeks): [sleepdata.org](https://sleepdata.org/datasets/shhs) |
| **MASS** | Optional cross-dataset sleep transfer | Montreal Archive of Sleep Studies | Separate licence |
| **CHB-MIT Scalp EEG** | Seizure detection | Paediatric, multi-hour recordings | [physionet.org](https://physionet.org/content/chbmit) |
| **TUSZ** | Optional larger/harder seizure corpus | Largest annotated seizure corpus | [Request form](https://isip.piconepress.com/projects/nedc/html/tuh_eeg) |

**Priority order:**
1. Sleep-EDF Sleep Cassette (153 nights) — standard first benchmark
2. SHHS subset (~1000 nights) and CHB-MIT — main experiments
3. TUSZ and MASS — only if time allows

> ⚠️ **Action item:** Submit the **SHHS (NSRR) data-use request first** — approval takes 1–2 weeks and blocks the main experiments.

Sleep scoring follows **AASM** conventions (W, N1, N2, N3, REM). Sleep-EDF uses R&K annotations; merge S3+S4 into N3 and handle movement/unscored epochs consistently, documenting this in the paper.

---

## 9. Preprocessing Pipeline

| Step | Details |
|------|---------|
| **1. Channel selection** | Sleep-EDF: Fpz-Cz (+ Pz-Oz as second view). SHHS: central derivation(s). CHB-MIT: fixed common bipolar montage |
| **2. Resampling** | Bring each dataset to one rate per task; record it, since the pole-to-Hz mapping depends on `f_s` |
| **3. Filtering** | Band-limit to ~0.3–45 Hz; notch at 50/60 Hz as needed |
| **4. Segmentation** | Sleep: 30 s epochs aligned to hypnogram. Seizure: fixed windows with overlap, labelled from annotations |
| **5. Normalisation** | Per-recording (or per-epoch) z-scoring; no leakage across splits |
| **6. Storage** | Cache as float16 arrays |
| **7. Splits** | **Subject-wise only** — never epoch-wise — to avoid leakage |

---

## 10. Experimental Design

| Experiment | Dataset | Protocol | Purpose |
|-----------|---------|---------|---------|
| **E1** Pole-placement analysis | — (analytic) | §5.1 script | RQ1 |
| **E2** Sleep benchmark | Sleep-EDF (153 nights) | 20-fold CV | Primary accuracy comparison |
| **E3** Scale & data efficiency | SHHS (~1000 nights) | Train on 5%, 10%, 25%, 50%, 100% of nights | RQ2, H2 |
| **E4** Context length | Sleep-EDF / SHHS | Vary context from 1 epoch to full night | H5 |
| **E5** Seizure detection | CHB-MIT | Leave-one-subject-out (LOSO) | RQ2 on seizures |
| **E6** Selectivity analysis | Sleep-EDF | Δ_t aligned to hypnogram | RQ3, H3 |
| **E7** Cross-dataset transfer | Sleep-EDF → SHHS (→ MASS optional) | Train on one, test on other | RQ4 |
| **E8** *(optional)* Harder seizures | TUSZ | Standard split | Robustness |

Use ≥ 3 seeds and report mean ± std; use paired tests across folds or subjects where possible.

---

## 11. Baselines

**Sleep staging**
- DeepSleepNet (Supratak et al., 2017)
- AttnSleep (Eldele et al., 2021)
- U-Sleep (Perslev et al., 2021)
- Transformer sequence models (epoch-level and long-context variants)
- S4D with default initialisation
- Mamba with default initialisation
- EEGM2 (Mamba-2-based self-supervised EEG model, 2025)

**Seizure detection**
- CHB-MIT standard pipelines (e.g. Shoeb, 2009)
- S4D and Mamba with default initialisation

---

## 12. Evaluation Protocol & Metrics

**Sleep staging**
- Overall accuracy, macro-F1, Cohen's κ
- Per-stage F1 (N1 is the hardest stage)
- Confusion matrix and transition-epoch accuracy

**Seizure detection**
- Event-level sensitivity
- False alarms per hour
- Detection latency

**Analysis outputs**
- Pole-placement plots (poles in Hz, before and after training)
- Accuracy vs. context length
- Accuracy vs. number of training nights

---

## 13. Ablations & Analysis Plots

**Ablations**

| Ablation | Question answered |
|---------|-----------------|
| Default vs. Band-Init vs. Band-Fixed | Does the prior help? Does training `A` matter? |
| **Band-Init vs. shuffled-frequency control** | Is it EEG-specific, or just oscillatory poles? |
| Mode allocation per band | Which bands carry the gain (spindle/sigma, delta)? |
| κ (bandwidth scale) and Multi-Q | Memory vs. selectivity trade-off |
| Selective vs. non-selective (fixed Δ) | Does input-dependent Δ_t matter with this prior? |
| State size N, depth | Parameter-matched fairness check |
| Sampling rate | Sensitivity of the pole-to-Hz mapping |
| Single vs. dual channel | Channel-dependence of the gain |

**Planned figures for the paper**

1. Kernel impulse response and frequency response — default vs. band init
2. Pole maps in physical frequency with band shading and Nyquist line
3. Accuracy vs. training nights (data-efficiency curve)
4. Accuracy vs. context length
5. Δ_t trace over a night overlaid on the hypnogram
6. Per-stage F1 bar chart highlighting N1

---

## 14. Compute Plan

**Reference machine:** RTX 3060 (12 GB VRAM), 128 GB RAM — **comfortable, ~1–2 GPU-days total**

| Item | Estimate |
|------|---------|
| Sleep-EDF 20-fold CV | 2–4 h per run |
| SHHS subset run | 4–8 h per run |
| CHB-MIT LOSO | 4–6 h per run |
| GPU memory | 2–6 GB |
| System RAM | Sleep-EDF < 2 GB · 1000 SHHS nights ≈ 16 GB · CHB-MIT ≈ 40 GB (all fit) |
| Disk | 100–200 GB |

---

## 15. Repository Structure

```
.
├── README.md
├── requirements.txt
├── configs/                     # YAML configs per dataset / variant / ablation
│   ├── sleep_edf.yaml
│   ├── shhs_subset.yaml
│   ├── chbmit.yaml
│   └── init/                    # default_real, s4d_lin, s4d_inv, band_init, ...
├── data/
│   ├── raw/                     # downloaded datasets (not tracked)
│   └── processed/               # cached float16 arrays and split files
├── src/
│   ├── data/                    # loaders, preprocessing, subject-wise splits
│   ├── models/
│   │   ├── ssm_block.py         # selective SSM block
│   │   ├── init_bands.py        # rhythm-aware pole placement
│   │   ├── backbones.py         # Mamba / S4D / baselines
│   │   └── heads.py             # sleep and seizure output heads
│   ├── analysis/
│   │   ├── kernel_spectrum.py   # K(t), K̂(ω), band fractions, aliasing
│   │   ├── pole_plots.py
│   │   └── delta_gating.py      # Δ_t vs. hypnogram
│   ├── train.py
│   ├── evaluate.py
│   └── metrics.py               # κ, macro-F1, event sensitivity, FA/h, latency
├── scripts/                     # download, preprocess, run sweeps
├── notebooks/                   # exploratory analysis
├── results/                     # tables, logs, checkpoints (not tracked)
├── figures/
└── paper/                       # LaTeX source (8–9 pages)
```

---

## 16. Setup & Installation

```bash
# 1. Create environment
conda create -n eeg-ssm python=3.10 -y
conda activate eeg-ssm

# 2. PyTorch — match your CUDA version
pip install torch torchvision torchaudio

# 3. Mamba and core dependencies
pip install mamba-ssm causal-conv1d
pip install mne numpy scipy pandas scikit-learn matplotlib pyyaml tqdm wfdb

# 4. Project dependencies
pip install -r requirements.txt
```

> **Windows note:** `mamba-ssm` requires a CUDA toolchain compatible with your PyTorch build. Use WSL2 or a Linux environment on Windows.

---

## 17. Usage

```bash
# Download open datasets
python scripts/download.py --dataset sleep_edf_cassette
python scripts/download.py --dataset chbmit

# Preprocess
python -m src.data.preprocess --config configs/sleep_edf.yaml

# E1: pole-placement analysis
python -m src.analysis.kernel_spectrum \
    --init s4d_lin s4d_inv s4d_real band_init \
    --fs 100 --delta-range 0.001 0.1 --bands default

# E2: sleep benchmark — band-aware init
python -m src.train --config configs/sleep_edf.yaml --init band_init --seed 0

# E2: default-init baseline
python -m src.train --config configs/sleep_edf.yaml --init s4d_real --seed 0

# E3: data-efficiency sweep (SHHS subset)
python scripts/sweep_nights.py \
    --config configs/shhs_subset.yaml \
    --fractions 0.05 0.1 0.25 0.5 1.0

# E5: seizure detection (leave-one-subject-out)
python -m src.train --config configs/chbmit.yaml --protocol loso --init band_init

# E6: selectivity analysis
python -m src.analysis.delta_gating --ckpt results/sleep_edf/band_init/best.pt
```

---

## 18. Results

*Results will be filled in after experiments complete.*

**Sleep staging — Sleep-EDF, 20-fold CV**

| Model | Init | Acc | Macro-F1 | κ | N1 F1 |
|-------|------|-----|----------|---|-------|
| DeepSleepNet | — | TBD | TBD | TBD | TBD |
| AttnSleep | — | TBD | TBD | TBD | TBD |
| U-Sleep | — | TBD | TBD | TBD | TBD |
| S4D | default | TBD | TBD | TBD | TBD |
| Mamba | default | TBD | TBD | TBD | TBD |
| EEGM2 | — | TBD | TBD | TBD | TBD |
| **Ours** | **band-init** | TBD | TBD | TBD | TBD |

**Seizure detection — CHB-MIT, LOSO**

| Model | Sensitivity | FA/hour | Latency (s) |
|-------|------------|---------|-------------|
| Mamba (default) | TBD | TBD | TBD |
| **Ours** | TBD | TBD | TBD |

**Data efficiency — SHHS subset**

| Training nights | Default Mamba (κ) | Band-init (κ) |
|----------------|:-----------------:|:-------------:|
| 5% | TBD | TBD |
| 25% | TBD | TBD |
| 100% | TBD | TBD |

---

## 19. Risks & Mitigations

| Risk | Mitigation |
|------|-----------|
| "Mamba for EEG" is not novel — papers are multiplying quickly | Make the **kernel-spectrum analysis and physiological initialisation** the core contribution |
| Sleep staging is near ceiling (κ ≈ 0.8) | Emphasise **data efficiency, N1 F1, and transition performance** |
| A close paper may already exist | Search Google Scholar and arXiv (last 12 months) before starting; adjust contribution if needed |
| Gains come from "any oscillatory init", not EEG-specific | Include the **shuffled-frequency control ablation** |
| Complex `A` not supported by the stock Mamba CUDA kernel | Use an S4D-style pure-PyTorch path or a complex-capable fork |
| SHHS approval delay | File the NSRR request immediately |
| Label convention mismatch (R&K vs. AASM) | Document and fix the mapping early |
| Bandwidth–memory trade-off hurts long-range context | Multi-Q modes and selective Δ_t; analyse explicitly |

---

## 20. Suggested Timeline

| Week | Tasks |
|------|-------|
| **0** | Literature check (Scholar + arXiv, last 12 months); submit SHHS and TUSZ requests |
| **1** | Environment setup; Sleep-EDF and CHB-MIT download and preprocessing; E1 pole-placement analysis |
| **2** | Implement band-aware init and baselines; first Sleep-EDF runs (E2) |
| **3** | Ablations, shuffled control, context-length study (E4); SHHS subset (E3) once approved |
| **4** | Seizure experiments (E5), Δ_t analysis (E6), cross-dataset transfer (E7) |
| **5** | Figures, writing (8–9 pages), reproducibility pass, repository cleanup |

---

## 21. References

1. A. Gu, K. Goel, C. Ré. *Efficiently modeling long sequences with structured state spaces (S4).* ICLR 2022.
2. A. Gu, A. Gupta, K. Goel, C. Ré. *On the parameterization and initialization of diagonal state space models (S4D).* NeurIPS 2022.
3. A. Gu, T. Dao. *Mamba: linear-time sequence modeling with selective state spaces.* COLM 2024. ([arXiv:2312.00752](https://arxiv.org/abs/2312.00752))
4. T. Dao, A. Gu. *Transformers are SSMs: generalized models and efficient algorithms through structured state space duality (Mamba-2).* ICML 2024.
5. *EEGM2: an efficient Mamba-2-based self-supervised framework for long-sequence EEG modeling.* arXiv, 2025.
6. M. Perslev et al. *U-Sleep: resilient high-frequency sleep staging.* npj Digital Medicine 4, 2021.
7. E. Eldele et al. *An attention-based deep learning approach for sleep stage classification with single-channel EEG (AttnSleep).* IEEE TNSRE 29, 2021.
8. A. Supratak, H. Dong, C. Wu, Y. Guo. *DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG.* IEEE TNSRE 25(11), 2017.
9. B. Kemp et al. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE TBME 47(9), 2000.
10. A. Shoeb. *Application of machine learning to epileptic seizure onset detection and treatment.* PhD thesis, MIT, 2009.

> **Note:** Confirm volume, page numbers, and download URLs before citing in the paper.

---

*Course: CS1503, NIT Jamshedpur — Problem 13 (EEG, long recordings)*
#   M L - P R O J E C T  
 
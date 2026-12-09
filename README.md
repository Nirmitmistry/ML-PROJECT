# Rhythm-Aware Selective State-Space Models for Hours-Long EEG

**Matching SSM kernel spectra to brain rhythms for sleep staging and seizure detection**

> NIT Jamshedpur · CS1503 · Problem 13 — EEG (long recordings)
> Target paper size: 8–9 pages · Target venues: NeurIPS, ICLR, IEEE JBHI, IEEE TNSRE, ML4H, CHIL

---

## Table of Contents

1. [Overview](#1-overview)
2. [Motivation](#2-motivation)
3. [Core Idea in One Picture](#3-core-idea-in-one-picture)
4. [Research Questions and Hypotheses](#4-research-questions-and-hypotheses)
5. [Mathematical Core](#5-mathematical-core)
6. [Method: Rhythm-Aware Initialisation](#6-method-rhythm-aware-initialisation)
7. [Model Architecture](#7-model-architecture)
8. [Datasets](#8-datasets)
9. [Preprocessing Pipeline](#9-preprocessing-pipeline)
10. [Experimental Design](#10-experimental-design)
11. [Baselines](#11-baselines)
12. [Evaluation Protocol and Metrics](#12-evaluation-protocol-and-metrics)
13. [Ablations and Analysis Plots](#13-ablations-and-analysis-plots)
14. [Compute Plan](#14-compute-plan)
15. [Proposed Repository Structure](#15-proposed-repository-structure)
16. [Setup and Installation](#16-setup-and-installation)
17. [Usage](#17-usage)
18. [Results (to be filled)](#18-results-to-be-filled)
19. [Risks and Mitigations](#19-risks-and-mitigations)
20. [Suggested Timeline](#20-suggested-timeline)
21. [References](#21-references)

---

## 1. Overview

Sleep staging and seizure monitoring both need to reason over **minutes to hours** of EEG. A single night of polysomnography at 100 Hz is roughly 2.9 million samples per channel. Quadratic self-attention handles this poorly. **Selective state-space models (SSMs)** such as Mamba scale **linearly** in sequence length, so they are a natural fit.

This project asks a sharper question than "does Mamba work on EEG?":

> An SSM's linear kernel is a **sum of damped oscillations**. EEG rhythms (delta, theta, alpha, sleep spindles) are also damped oscillations. Can we **place the SSM's poles directly on EEG frequency bands** and gain accuracy, data efficiency, and interpretability?

The work has three parts:

1. **Analysis.** Treat each SSM kernel as a **filter bank**, derive its frequency response, and measure where the default S4D and Mamba initialisations actually put their poles relative to physiological bands.
2. **Method.** Initialise the state matrix `A` so its poles cover **0.5–45 Hz** with bandwidths matching EEG bands, while keeping Mamba's **input-dependent selectivity**.
3. **Evaluation.** Test on full-night sleep recordings (Sleep-EDF, SHHS) and multi-hour seizure recordings (CHB-MIT), with emphasis on long-context accuracy and data efficiency.

**The kernel-spectrum analysis and the physiological initialisation are the core contribution.** "Mamba applied to EEG" alone is not.

---

## 2. Motivation

| Challenge | Why it matters | How this project addresses it |
|---|---|---|
| Very long sequences | Sleep stage depends on context across many 30 s epochs; seizures evolve over minutes | Linear-time SSM backbone |
| Quadratic attention cost | Memory and time blow up at millions of samples | SSM recurrence and convolution view |
| Generic SSM initialisation | S4D/Mamba defaults are designed for generic long-range tasks, not for 0.5–45 Hz neural rhythms | Physiology-aware pole placement |
| Label scarcity | Clinical annotation is expensive | Better prior should give better data efficiency |
| Hard stages and transitions | N1 and stage transitions limit current accuracy | Selective Δ acts as an adaptive time-warp |

Overall sleep-staging accuracy is already near ceiling (Cohen's kappa ≈ 0.8). The realistic win is therefore in **data efficiency**, **N1 F1**, and **transition performance**, not headline accuracy.

---

## 3. Core Idea in One Picture

```
 EEG (long)         Input-dependent Δ_t           Bank of damped resonators
 x(t) ───────────►  Δ_t = softplus(Linear(x_t)) ──► modes (α_k, ω_k) placed on EEG bands
                                                      │
        delta   theta   alpha   sigma    beta   gamma  │   K(t) = Σ_k c_k · exp((-α_k + iω_k) t)
       0.5-4    4-8     8-13   11-16    13-30  30-45   │
         ▲        ▲       ▲       ▲        ▲      ▲     ▼
         └────────┴───────┴───────┴────────┴──────┴── each mode = one resonant filter
                                                      │
                                       Classification head (sleep stage / seizure vs. background)
```

---

## 4. Research Questions and Hypotheses

**RQ1 (analysis).** Where do the default S4D and Mamba poles lie in physical frequency, and what fraction falls in physiologically relevant bands at a given sampling rate?

**RQ2 (method).** Does placing poles on EEG bands improve accuracy over default initialisation, especially in the low-data regime?

**RQ3 (selectivity).** Does the learned input-dependent step size Δ_t behave like a gate, lengthening memory in stable sleep and shortening it at transitions or seizure onset?

**RQ4 (robustness).** Does the physiological prior transfer across datasets (Sleep-EDF → SHHS/MASS) and across tasks (sleep → seizure)?

| ID | Hypothesis | Test |
|---|---|---|
| H1 | Default S4D-Lin/Inv and Mamba (S4D-Real) place a small fraction of modes in 0.5–45 Hz at typical EEG sampling rates | Pole-placement analysis (Section 5.1) |
| H2 | Band-aware init beats default init at equal parameters, with larger gains at small training-set sizes | Accuracy vs. number of training nights |
| H3 | Learned Δ_t is smaller (longer memory) in stable stages (N2, N3, REM) and larger around transitions | Δ_t statistics aligned to hypnogram |
| H4 | Gains concentrate on N1 and transition epochs | Per-stage F1, transition-window accuracy |
| H5 | Accuracy improves with context length, and the physiological init benefits more from longer context | Accuracy vs. context length |

---

## 5. Mathematical Core

### 5.0 Setup

A diagonal continuous-time SSM:

```
h'(t) = A h(t) + B x(t),     y(t) = C h(t),     A = diag(−α_k + i ω_k)
```

Its impulse response is a bank of damped oscillators:

```
K(t) = Σ_k c_k · exp((−α_k + i ω_k) t)
```

with decay rate `α_k > 0` (1/s) and angular frequency `ω_k` (rad/s).

### 5.1 Frequency response and pole placement (Core item 1)

Taking the Fourier transform:

```
K̂(ω) = Σ_k c_k / (iω + α_k − iω_k)
```

Each term is a **resonant filter**:

- **Centre frequency:** `ω_k` (that is, `f_k = ω_k / 2π` Hz)
- **Half-power bandwidth:** `|ω − ω_k| = α_k`, giving a full width of `2α_k` in rad/s, equivalently `α_k / π` Hz
- **Quality factor:** `Q_k = ω_k / (2 α_k)`

**To derive for the paper: how defaults place poles**

| Initialisation | Definition (state index n, size N) | Behaviour |
|---|---|---|
| **S4D-Real** (what Mamba uses) | `A_n = −(n+1)`, purely real | No oscillation. Each mode is a **low-pass** filter with time constant `1/((n+1)Δ)`. Oscillatory structure must come from Δ, the conv1d, and gating, not from poles |
| **S4D-Lin** | `A_n = −½ + iπn` | Centres **linearly spaced** in frequency, all with the same decay `½` |
| **S4D-Inv** | `A_n = −½ + i (N/π)(N/(2n+1) − 1)` | Centres spaced like inverse (harmonic-like) spacing, denser at low frequency |

**Converting to Hz.** If the discrete step is `Δ` (in units of one sample) and the sampling rate is `f_s`, a continuous-time mode at `ω_k` appears at

```
f_k [Hz] = (ω_k / 2π) · Δ · f_s
```

For S4D-Lin, `f_n = (n/2) · Δ · f_s`. For example, with `f_s = 100 Hz`:

- Δ = 0.01 gives `f_n = 0.5 n Hz`, so 64 state dims (32 complex modes) cover 0–15.5 Hz only
- Δ = 0.1 gives `f_n = 5 n Hz`, so only modes `n ≤ 10` are below Nyquist; the rest **alias**

The deliverable is a script that, for each init, `f_s ∈ {100, 125, 256} Hz`, and Δ range (Mamba samples Δ log-uniformly in `[0.001, 0.1]`), reports:

- the **fraction of modes inside each band** (delta 0.5–4, theta 4–8, alpha 8–13, sigma 11–16, beta 13–30, gamma 30–45 Hz),
- the fraction **above Nyquist** (aliased),
- the fraction **below 0.5 Hz** (effectively DC/drift),
- a plot of `|K̂(f)|` summed over modes.

### 5.2 Discretisation and aliasing (Core item 2)

Zero-order hold maps continuous poles to discrete poles:

```
Ā_k = exp(Δ(−α_k + i ω_k)),     |Ā_k| = exp(−α_k Δ),     arg Ā_k = ω_k Δ
```

- **Aliasing condition:** `ω_k Δ < π` (equivalently `f_k < f_s / 2`). Modes violating it fold back into the band and corrupt the filter bank.
- **Effective memory length:** the amplitude decays by `1/e` after `1/α_k` seconds (`1/(α_k Δ)` steps).

**Design tension to discuss in the paper.** A resonance with half-power bandwidth `Δf` has memory of roughly `1/(π Δf)`. A band-matched alpha mode (5 Hz wide) forgets in tens of milliseconds, far shorter than the minutes of context we want. Long memory therefore needs **narrow-Q modes**, **multi-timescale modes**, or **selective Δ_t** (below). Quantifying this bandwidth-versus-memory trade-off is part of the analysis.

### 5.3 Selectivity as an adaptive time-warp (Core item 3)

Mamba makes the step size input-dependent:

```
Δ_t = softplus(W_Δ x_t + b_Δ),    Ā_t = exp(Δ_t A),    B̄_t ≈ Δ_t B_t
```

Interpretation as a gate:

- **Small Δ_t** → `Ā_t ≈ I`: state barely decays, new input barely written → **long memory, stable stage** (N2, N3, REM)
- **Large Δ_t** → `Ā_t → 0`: state forgets, current input dominates → **short memory, transition or event** (stage change, seizure onset)

Effective memory length becomes input-dependent: `1 / (α_k Δ_t)`. For rhythm-aware init, Δ_t also **scales the centre frequency** (`f_k Δ_t f_s`), so selectivity is a controlled time-warp of the filter bank rather than an arbitrary rescale. H3 tests whether the trained Δ_t actually behaves this way.

---

## 6. Method: Rhythm-Aware Initialisation

### 6.1 Band table

| Band | Range (Hz) | Role |
|---|---|---|
| Slow oscillation | 0.5–1 | N3 / slow-wave sleep |
| Delta | 0.5–4 | N3, deep sleep |
| Theta | 4–8 | N1, REM, drowsiness |
| Alpha | 8–13 | Relaxed wake, eyes closed |
| Sigma (spindles) | 11–16 | N2 hallmark |
| Beta | 13–30 | Active wake, arousal |
| Gamma (low) | 30–45 | Fast activity; upper limit set by line noise and filtering |

### 6.2 Allocation

Choose `K = N/2` complex modes (conjugate pairs give real outputs). Allocate modes per band, for example (N = 64, K = 32):

| Slow osc. | Delta | Theta | Alpha | Sigma | Beta | Gamma |
|---|---|---|---|---|---|---|
| 3 | 6 | 4 | 4 | 4 | 7 | 4 |

Within a band, place centres **log-spaced** (or uniform for narrow bands). The allocation itself is a hyperparameter and is ablated.

### 6.3 Decay (bandwidth) matching

Set `α_k` from the band's width so the resonance covers it:

```
α_k = π · BW_band · κ        (κ = 1 matches half-power width to the band; κ < 1 gives sharper, longer-memory modes)
```

Work in **physical units** (Hz, seconds) and set the base step `Δ_0 = 1/f_s`, so poles sit where intended before selectivity scales them.

### 6.4 Variants to compare

| Variant | Description |
|---|---|
| **Default-Real** | Mamba S4D-Real init |
| **Default-Lin / Inv** | S4D-Lin and S4D-Inv |
| **Band-Fixed** | Band-placed poles, `A` frozen |
| **Band-Init (main)** | Band-placed poles, `A` trainable |
| **Band-Init + Reg** | Trainable `A` with a penalty keeping poles near `[0.5, 45]` Hz |
| **Band-Init, shuffled** | Same pole statistics at random frequencies (control: is it the *physiology* or just oscillatory poles?) |
| **Multi-Q** | Several Q values per band for multi-timescale memory |

The **shuffled/random-frequency control** is the most important ablation: it separates "oscillatory initialisation helps" from "*EEG-matched* initialisation helps".

---

## 7. Model Architecture

```
Raw EEG epoch stream  (C channels, f_s Hz)
        │
   Per-epoch / per-window normalisation
        │
   Patch / conv stem  (local feature extractor, stride s)
        │
   ┌───────────────────────────────┐
   │  N_layers × Selective SSM block │   Mamba block with Band-Init A
   │   - in-projection + conv1d      │
   │   - selective scan (Δ_t,B_t,C_t)│
   │   - gating + out-projection     │
   │   - residual + norm             │
   └───────────────────────────────┘
        │
   Task head
     • Sleep: per-epoch 5-class (W, N1, N2, N3, REM) over 30 s epochs
     • Seizure: per-window seizure / non-seizure with event post-processing
```

Notes:

- Implementation in **PyTorch** using the **`mamba-ssm`** library; custom `A_log`/complex-`A` initialisation hooks for the band-aware variants (the stock Mamba kernel assumes real `A`, so complex-valued variants may need a pure-PyTorch S4D-style path or a Mamba-2/complex fork).
- Keep **parameter counts matched** across variants so comparisons are fair.
- Sleep models see long context (many consecutive epochs); seizure models see multi-minute windows or full-record streaming.

---

## 8. Datasets

| Dataset | Use | Size / notes | Access |
|---|---|---|---|
| **Sleep-EDF Expanded** | Primary sleep benchmark | 197 PSG nights; Fpz-Cz and Pz-Oz EEG. Start with the **Sleep Cassette** part (153 nights) | Open: <https://physionet.org/content/sleep-edfx> |
| **SHHS (via NSRR)** | Large-scale sleep, data-efficiency and scale curves | ~5800 nights; use a **~1000-night subset** | Data-use request, allow 1–2 weeks: <https://sleepdata.org/datasets/shhs> |
| **MASS** | Optional cross-dataset sleep transfer | Montreal Archive of Sleep Studies (search: MASS sleep dataset CEAMS) | Separate licence (skipped on the reference machine) |
| **CHB-MIT Scalp EEG** | Seizure detection | Paediatric, multi-hour recordings | Open: <https://physionet.org/content/chbmit> |
| **TUSZ (TUH Seizure)** | Optional larger, harder seizure corpus | Largest annotated seizure corpus | Request form: <https://isip.piconepress.com/projects/nedc/html/tuh_eeg> |

**Priority order**

1. Sleep-EDF Sleep Cassette (153 nights), the standard first benchmark
2. SHHS subset (~1000 nights) and CHB-MIT, the main experiments
3. TUSZ and MASS, only if time allows
4. Skip all ~5800 SHHS nights

> **Action item:** submit the **SHHS (NSRR) data-use request first**; approval takes 1–2 weeks and blocks the main experiments.

Sleep scoring follows **AASM** conventions (W, N1, N2, N3, REM). Sleep-EDF is annotated with R&K; merge S3 and S4 into N3 and handle movement/unscored epochs consistently, and state this in the paper.

---

## 9. Preprocessing Pipeline

1. **Channel selection.** Sleep-EDF: Fpz-Cz (and Pz-Oz as a second view). SHHS: central EEG derivation(s). CHB-MIT: fixed common bipolar montage across subjects.
2. **Resampling.** Bring each dataset to one rate per task and record it, because pole-to-Hz mapping depends on `f_s`.
3. **Filtering.** Band-limit to roughly 0.3–45 Hz (notch at 50/60 Hz as needed).
4. **Segmentation.** Sleep: 30 s epochs aligned to hypnogram. Seizure: fixed windows with overlap, labelled from annotations.
5. **Normalisation.** Per-recording (or per-epoch) z-scoring, no leakage across splits.
6. **Storage.** Cache as float16 arrays; sizes in Section 14 assume this.
7. **Splits.** Subject-wise only, never epoch-wise, to avoid leakage.

---

## 10. Experimental Design

| Experiment | Dataset | Protocol | Purpose |
|---|---|---|---|
| E1 Pole-placement analysis | none (analytic) | Section 5.1 script | RQ1 |
| E2 Sleep benchmark | Sleep-EDF (153 nights) | 20-fold CV | Primary accuracy comparison |
| E3 Scale and data efficiency | SHHS (~1000 nights) | Train on 5%, 10%, 25%, 50%, 100% of nights | RQ2, H2 |
| E4 Context length | Sleep-EDF / SHHS | Vary context from 1 epoch to full night | H5 |
| E5 Seizure detection | CHB-MIT | Leave-one-subject-out (LOSO) | RQ2 on seizures |
| E6 Selectivity analysis | Sleep-EDF | Δ_t aligned to hypnogram | RQ3, H3 |
| E7 Cross-dataset transfer | Sleep-EDF → SHHS (→ MASS optional) | Train on one, test on other | RQ4 |
| E8 (optional) Harder seizures | TUSZ | Standard split | Robustness |

Use multiple seeds (≥3) and report mean ± std; use paired tests across folds or subjects where possible.

---

## 11. Baselines

- **DeepSleepNet** (Supratak et al., 2017)
- **AttnSleep** (Eldele et al., 2021)
- **U-Sleep** (Perslev et al., 2021)
- **Transformer sequence models** (epoch-level and long-context variants)
- **S4D** with default initialisation
- **Mamba** with default initialisation
- **EEGM2** (Mamba-2-based self-supervised EEG model, 2025)

For seizure detection, compare against CHB-MIT-standard pipelines (e.g. Shoeb, 2009) and the above sequence backbones.

---

## 12. Evaluation Protocol and Metrics

**Sleep staging**

- Accuracy
- Macro-F1
- Cohen's kappa
- **Per-stage F1** (N1 is the hardest)
- Confusion matrix and transition-epoch accuracy

**Seizure detection**

- **Event-level sensitivity**
- **False alarms per hour**
- **Detection latency**

**Analysis outputs**

- Pole-placement plots (poles in Hz, before and after training)
- Accuracy vs. **context length**
- Accuracy vs. **number of training nights**

---

## 13. Ablations and Analysis Plots

| Ablation | Question answered |
|---|---|
| Default vs. Band-Init vs. Band-Fixed | Does the prior help, and does training `A` matter? |
| **Band-Init vs. shuffled-frequency control** | Is it EEG-specific, or just oscillatory poles? |
| Mode allocation per band | Which bands carry the gain (spindle sigma, delta)? |
| κ (bandwidth scale) and Multi-Q | Memory vs. selectivity trade-off |
| Selective vs. non-selective (fixed Δ) | Does input-dependent Δ_t matter with this prior? |
| State size N, depth | Parameter-matched fairness |
| Sampling rate | Sensitivity of the pole-to-Hz mapping |
| Single vs. dual channel | Channel-dependence of the gain |

**Figures planned for the paper**

1. Kernel impulse and frequency response for default vs. band init
2. Pole maps in physical frequency, with band shading and Nyquist line
3. Accuracy vs. training nights (data efficiency curve)
4. Accuracy vs. context length
5. Δ_t trace over a night overlaid on the hypnogram
6. Per-stage F1 bar chart highlighting N1

---

## 14. Compute Plan

Reference machine: **RTX 3060 (12 GB), 128 GB RAM**. Verdict: **comfortable**, about **1–2 GPU-days total**.

| Item | Estimate |
|---|---|
| Sleep-EDF 20-fold CV | ≈ 2–4 h per run |
| SHHS subset run | ≈ 4–8 h per run |
| CHB-MIT LOSO | ≈ 4–6 h per run |
| GPU memory | 2–6 GB |
| System RAM | Sleep-EDF < 2 GB; 1000 SHHS nights ≈ 16 GB; CHB-MIT ≈ 40 GB in float16, all fit in RAM |
| Disk | 100–200 GB |

---

## 15. Proposed Repository Structure

```
.
├── README.md
├── requirements.txt
├── configs/                  # YAML configs per dataset / variant / ablation
│   ├── sleep_edf.yaml
│   ├── shhs_subset.yaml
│   ├── chbmit.yaml
│   └── init/                 # default_real, s4d_lin, s4d_inv, band_init, band_fixed, shuffled...
├── data/
│   ├── raw/                  # downloaded datasets (not tracked)
│   └── processed/            # cached float16 arrays, split files
├── src/
│   ├── data/                 # loaders, preprocessing, subject-wise splits
│   ├── models/
│   │   ├── ssm_block.py      # selective SSM block
│   │   ├── init_bands.py     # rhythm-aware pole placement
│   │   ├── backbones.py      # Mamba / S4D / baselines
│   │   └── heads.py          # sleep and seizure heads
│   ├── analysis/
│   │   ├── kernel_spectrum.py    # K(t), K̂(ω), band fractions, aliasing check
│   │   ├── pole_plots.py
│   │   └── delta_gating.py       # Δ_t vs. hypnogram
│   ├── train.py
│   ├── evaluate.py
│   └── metrics.py            # kappa, macro-F1, event sensitivity, FA/h, latency
├── scripts/                  # download, preprocess, run sweeps
├── notebooks/                # exploratory analysis
├── results/                  # tables, logs, checkpoints (not tracked)
├── figures/
└── paper/                    # LaTeX source (8–9 pages)
```

---

## 16. Setup and Installation

```bash
# 1. Environment
conda create -n eeg-ssm python=3.10 -y
conda activate eeg-ssm

# 2. PyTorch (match your CUDA version)
pip install torch torchvision torchaudio

# 3. Mamba and core dependencies
pip install mamba-ssm causal-conv1d
pip install mne numpy scipy pandas scikit-learn matplotlib pyyaml tqdm wfdb

# 4. Project
pip install -r requirements.txt
```

`mamba-ssm` needs a CUDA toolchain compatible with your PyTorch build; on Windows, use WSL2 or a Linux environment.

---

## 17. Usage

> Command names below are the intended interface; adjust to the final scripts.

```bash
# Download open datasets (Sleep-EDF, CHB-MIT)
python scripts/download.py --dataset sleep_edf_cassette
python scripts/download.py --dataset chbmit

# Preprocess
python -m src.data.preprocess --config configs/sleep_edf.yaml

# E1: pole-placement analysis
python -m src.analysis.kernel_spectrum --init s4d_lin s4d_inv s4d_real band_init \
    --fs 100 --delta-range 0.001 0.1 --bands default

# E2: sleep benchmark with band-aware init
python -m src.train --config configs/sleep_edf.yaml --init band_init --seed 0

# Default-init baseline for comparison
python -m src.train --config configs/sleep_edf.yaml --init s4d_real --seed 0

# E3: data-efficiency sweep on SHHS subset
python scripts/sweep_nights.py --config configs/shhs_subset.yaml --fractions 0.05 0.1 0.25 0.5 1.0

# E5: seizure detection, leave-one-subject-out
python -m src.train --config configs/chbmit.yaml --protocol loso --init band_init

# E6: selectivity analysis
python -m src.analysis.delta_gating --ckpt results/sleep_edf/band_init/best.pt
```

---

## 18. Results (to be filled)

**Sleep staging (Sleep-EDF, 20-fold CV)**

| Model | Init | Acc | Macro-F1 | Kappa | N1 F1 |
|---|---|---|---|---|---|
| DeepSleepNet | – | TBD | TBD | TBD | TBD |
| AttnSleep | – | TBD | TBD | TBD | TBD |
| U-Sleep | – | TBD | TBD | TBD | TBD |
| S4D | default | TBD | TBD | TBD | TBD |
| Mamba | default | TBD | TBD | TBD | TBD |
| EEGM2 | – | TBD | TBD | TBD | TBD |
| **Ours** | **band-init** | TBD | TBD | TBD | TBD |

**Seizure detection (CHB-MIT, LOSO)**

| Model | Sensitivity | FA/hour | Latency (s) |
|---|---|---|---|
| Mamba (default) | TBD | TBD | TBD |
| **Ours** | TBD | TBD | TBD |

**Data efficiency (SHHS subset)**

| Training nights | Default Mamba (kappa) | Band-init (kappa) |
|---|---|---|
| 5% | TBD | TBD |
| 25% | TBD | TBD |
| 100% | TBD | TBD |

---

## 19. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| **EEG-Mamba papers are multiplying quickly**; "Mamba for EEG" is not novel | Make the **kernel-spectrum analysis and physiological initialisation the core** of the contribution |
| Sleep staging is near ceiling (kappa ≈ 0.8) | Emphasise **data efficiency, N1, and transition performance** |
| A close paper may already exist | Before starting, **search Google Scholar and arXiv for the last 12 months** on this exact angle; adjust the contribution if needed |
| Gains come from "any oscillatory init", not EEG-specific | Include the **shuffled-frequency control** |
| Complex `A` not supported by the stock Mamba kernel | Use an S4D-style pure-PyTorch path for the analysis variants, or a complex-capable fork |
| SHHS approval delay | File the NSRR request immediately |
| Dataset label conventions differ (R&K vs. AASM) | Document and fix the label mapping early |
| Bandwidth-memory trade-off (Section 5.2) hurts long-range context | Multi-Q modes and selective Δ_t; analyse explicitly |

---

## 20. Suggested Timeline

| Phase | Tasks |
|---|---|
| Week 0 | Literature check (Scholar + arXiv, last 12 months); submit SHHS and TUSZ requests |
| Week 1 | Environment, Sleep-EDF/CHB-MIT download and preprocessing; E1 pole-placement analysis |
| Week 2 | Implement band-aware init and baselines; first Sleep-EDF runs (E2) |
| Week 3 | Ablations, shuffled control, context-length study (E4); SHHS subset (E3) once approved |
| Week 4 | Seizure experiments (E5), Δ_t analysis (E6), cross-dataset transfer (E7) |
| Week 5 | Figures, writing (8–9 pages), reproducibility pass, repository cleanup |

---

## 21. References

1. A. Gu, K. Goel, C. Ré. *Efficiently modeling long sequences with structured state spaces (S4).* ICLR 2022.
2. A. Gu, A. Gupta, K. Goel, C. Ré. *On the parameterization and initialization of diagonal state space models (S4D).* NeurIPS 2022.
3. A. Gu, T. Dao. *Mamba: linear-time sequence modeling with selective state spaces.* COLM 2024 (arXiv:2312.00752).
4. T. Dao, A. Gu. *Transformers are SSMs: generalized models and efficient algorithms through structured state space duality (Mamba-2).* ICML 2024.
5. *EEGM2: an efficient Mamba-2-based self-supervised framework for long-sequence EEG modeling.* arXiv, 2025.
6. M. Perslev et al. *U-Sleep: resilient high-frequency sleep staging.* npj Digital Medicine 4, 2021.
7. E. Eldele et al. *An attention-based deep learning approach for sleep stage classification with single-channel EEG (AttnSleep).* IEEE TNSRE 29, 2021.
8. A. Supratak, H. Dong, C. Wu, Y. Guo. *DeepSleepNet: a model for automatic sleep stage scoring based on raw single-channel EEG.* IEEE TNSRE 25(11), 2017.
9. B. Kemp et al. *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE TBME 47(9), 2000.
10. A. Shoeb. *Application of machine learning to epileptic seizure onset detection and treatment.* PhD thesis, MIT, 2009.

> Reference details and dataset links were compiled from well-known sources; **confirm volume, page numbers and download pages before citing.**

---

*Course: CS1503, NIT Jamshedpur — Problem 13 (EEG, long recordings).*
#   M L - P R O J E C T  
 
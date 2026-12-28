<p align="center">
  <img src="assets/ecg_hero_banner.svg" alt="CardioGuard AI — Cross-Country Phase-Invariant 12-Lead Clinical ECG Screening" width="100%" />
</p>

<p align="center">
  <a href="https://cardioguard-ecg.vercel.app"><img src="https://img.shields.io/badge/Live_Clinical_Workstation-cardioguard--ecg.vercel.app-0F766E?style=for-the-badge" alt="Live Demo" /></a>
  <img src="https://img.shields.io/badge/Clinical_Data-52%2C711_Real_12--Lead_ECGs-0F2942?style=for-the-badge" alt="Real ECG Count" />
  <img src="https://img.shields.io/badge/Phase--Drop_Recovery-97.9%25--99.3%25_(p%3D0.001)-1D4ED8?style=for-the-badge" alt="Phase Recovery" />
  <img src="https://img.shields.io/badge/Runtime-Python_3.12_%7C_PyTorch_%7C_ONNX-334155?style=for-the-badge" alt="Stack" />
  <img src="https://img.shields.io/badge/Tests-10%2F10_Passing-047857?style=for-the-badge" alt="Tests Passing" />
</p>

---

## Executive Summary

**CardioGuard AI** is an end-to-end clinical machine learning platform and live 12-lead electrocardiogram (ECG) triage workstation built to flag life-threatening cardiac events—including **Myocardial Infarction (Heart Attack)**, **Atrial Fibrillation**, **ST/T-Wave Ischemia**, **Conduction Disturbances**, and **Ventricular/Atrial Hypertrophy**—in rural clinics and ambulances where an on-duty cardiologist is unavailable.

Every model in this repository is trained **exclusively on German clinical hospital data (PTB-XL v1.0.3)** with programmatically verified **zero patient overlap** between training, calibration, and internal test splits, and then evaluated **cold (zero-shot)** across independent multi-hospital cohorts in **China** (`CPSC 2018`, `CPSC-Extra`, `Chapman-Shaoxing`) and the **United States** (`Georgia G12EC`, Emory University Hospital). **Zero synthetic ECG data is used at any stage.**

Crucially, CardioGuard AI reproduces and operationalizes the causal filter phase-sensitivity discovery (*Garcia-Casas, October 2026*): real-time ECG monitor hardware filters introduce non-linear group delay dispersion that collapses standard deep ECG classifiers by **17.0 to 20.0 AUROC percentage points** across all three countries—even when signal magnitude is completely unchanged (`|H(f)| = 1.0`). By training with exact **Stochastic Rational All-Pass Phase Augmentation (`AP-Aug`)**, CardioGuard AI recovers **97.9% to 99.3%** of phase-induced degradation (`p = 0.0010` across all cohorts) while maintaining strong clean baseline discrimination and low calibration error (`ECE = 0.0226`).

- **Live Production Workstation:** [https://cardioguard-ecg.vercel.app](https://cardioguard-ecg.vercel.app)
- **Full Quantitative Report:** [RESULTS.md](RESULTS.md)
- **Structured Benchmark Artifact:** [reports/metrics/full_benchmark.json](reports/metrics/full_benchmark.json)

---

## Table of Contents

1. [Live Signal Physics and Multi-Country Demonstrations](#1-live-signal-physics-and-multi-country-demonstrations)
2. [System Architecture and Generalization Protocol](#2-system-architecture-and-generalization-protocol)
3. [Real Multi-Country Clinical Datasets and Harmonization](#3-real-multi-country-clinical-datasets-and-harmonization)
4. [Stochastic All-Pass Phase Augmentation and Filter Probes](#4-stochastic-all-pass-phase-augmentation-and-filter-probes)
5. [Dual-Backbone Deep Architecture and Calibration](#5-dual-backbone-deep-architecture-and-calibration)
6. [Cross-Country and Phase-Sensitivity Results](#6-cross-country-and-phase-sensitivity-results)
7. [Explainability, Calibration, and Clinical Fairness](#7-explainability-calibration-and-clinical-fairness)
8. [Serverless Production Architecture on Vercel](#8-serverless-production-architecture-on-vercel)
9. [Repository Structure](#9-repository-structure)
10. [Local Installation and Full Reproduction](#10-local-installation-and-full-reproduction)
11. [REST API Reference](#11-rest-api-reference)
12. [Automated Verification Suite](#12-automated-verification-suite)
13. [References and Clinical Safety Disclaimer](#13-references-and-clinical-safety-disclaimer)

---

## 1. Live Signal Physics and Multi-Country Demonstrations

### 1.1 Real-Time Unitary Phase Dispersion Sweep (`0 ms` to `135 ms`, `|H(f)| = 1.000`)

The animation below runs live ONNX inference on a **real German PTB-XL clinical recording** while sweeping a strictly unitary rational all-pass filter cascade (`|H(f)| = 1.0` across all frequencies, zero amplitude attenuation) from `0 ms` to `135 ms` peak group delay. Observe how phase dispersion visibly smears the QRS/ST complex in Lead V2 and causes the standard `XResNet1D-SE` baseline to collapse on Conduction Disturbance (`CD`) and trigger false alarms, while the **CardioGuard AP-Aug Ensemble** remains invariant across the entire sweep.

<p align="center">
  <img src="assets/phase_dispersion_sweep.gif" alt="Real-time unitary all-pass phase dispersion sweep showing Baseline collapse vs. CardioGuard AP-Aug stability" width="96%" />
</p>

### 1.2 Cold Zero-Shot Multi-Country Clinical Triage Tour

The animation below cycles through **four real hospital patients** across **Germany (PTB-XL Fold 10)**, **China (CPSC 2018, 11 Hospitals)**, **USA (Georgia G12EC, Emory University)**, and **China (Chapman-Shaoxing)**—rendered on calibrated `25 mm/s, 10 mm/mV` ECG paper with progressive scan telemetry, Class Activation Map (CAM) red salience overlay, top anatomical lead attribution, calibrated screening probabilities, and automated `STAT / URGENT / ROUTINE` emergency triage routing.

<p align="center">
  <img src="assets/cross_country_triage_tour.gif" alt="Multi-country real hospital ECG triage across Germany, China, and USA with Grad-CAM attribution" width="96%" />
</p>

---

## 2. System Architecture and Generalization Protocol

The end-to-end training, strict zero-leakage validation, cold external testing, and cloud serving workflow is designed so that **no sample, patient, normalization statistic, temperature parameter, or threshold from China or the United States ever touches training or model selection**.

```mermaid
flowchart LR
    subgraph GER["Germany Training and Calibration (PTB-XL v1.0.3)"]
        direction TB
        P1["Folds 1-8 Train<br/>17,418 ECGs / 15,023 Patients"]:::navy
        P2["Fold 9 Validation<br/>2,183 ECGs / 1,942 Patients"]:::blue
        P3["Fold 10 Held-Out Test<br/>2,198 ECGs / 1,904 Patients"]:::indigo
    end

    subgraph DSP["Canonical Signal Pipeline (100 Hz, mV)"]
        direction TB
        D1["12-Lead Reorder I..V6<br/>Polyphase Resample 100 Hz"]:::slate
        D2["Per-Lead Median DC Removal<br/>Physical Clip +-5 mV"]:::slate
        D3["Train-Only Global Stats<br/>Preserves LVH Voltages"]:::slate
        D1 --> D2 --> D3
    end

    subgraph TRAIN["Training and Calibration (Intel Arc 130T XPU, bf16)"]
        direction TB
        T1["Classical Baseline<br/>LightGBM (134 Physio Feats)"]:::gray
        T2["XResNet1D-SE Baseline<br/>Standard Physio Aug Only"]:::crimson
        T3["XResNet1D-SE + AP-Aug<br/>Controlled Phase Ablation"]:::teal
        T4["SE-Inception1D + AP-Aug<br/>Multi-Scale Kernels 5..41"]:::teal
        T5["Fold-9 Temperature Scaling<br/>High-Sensitivity Thresholds"]:::amber
        T3 --> T5
        T4 --> T5
    end

    subgraph COLD["Cold Zero-Shot External Cohorts (30,912 Real ECGs)"]
        direction TB
        E1["China: CPSC 2018<br/>6,877 ECGs (11 Hospitals)"]:::emerald
        E2["China: CPSC + Extra<br/>10,328 ECGs (1,513 MI)"]:::emerald
        E3["USA: Georgia G12EC<br/>10,338 ECGs (Emory Univ.)"]:::emerald
        E4["China: Chapman-Shaoxing<br/>10,246 ECGs (All 6 Classes)"]:::emerald
    end

    subgraph CLOUD["Production Cloud Deployment"]
        direction TB
        C1["ONNX Export Parity < 4e-6<br/>25.1 MB Total Weights"]:::purple
        C2["Vercel Fluid Compute<br/>FastAPI + ONNX Runtime"]:::purple
        C1 --> C2
    end

    P1 --> D1
    P2 --> D1
    P3 --> D1
    D3 --> T1
    D3 --> T2
    D3 --> T3
    D3 --> T4
    P2 -. "Val Selection and Calibration Only" .-> T5
    T5 --> P3
    T5 --> E1
    T5 --> E2
    T5 --> E3
    T5 --> E4
    T5 --> C1

    style GER fill:#EFF6FF,stroke:#1D4ED8,stroke-width:1.5px,color:#0F2942
    style DSP fill:#F1F5F9,stroke:#475569,stroke-width:1.5px,color:#0F2942
    style TRAIN fill:#F0FDFA,stroke:#0F766E,stroke-width:1.5px,color:#0F2942
    style COLD fill:#ECFDF5,stroke:#047857,stroke-width:1.5px,color:#0F2942
    style CLOUD fill:#F5F3FF,stroke:#6D28D9,stroke-width:1.5px,color:#0F2942

    classDef navy fill:#0F2942,stroke:#091A2B,color:#FFFFFF,stroke-width:1.5px;
    classDef blue fill:#1D4ED8,stroke:#1E3A8A,color:#FFFFFF,stroke-width:1.5px;
    classDef indigo fill:#3730A3,stroke:#312E81,color:#FFFFFF,stroke-width:1.5px;
    classDef slate fill:#334155,stroke:#1E293B,color:#F8FAFC,stroke-width:1.5px;
    classDef gray fill:#475569,stroke:#334155,color:#FFFFFF,stroke-width:1.5px;
    classDef crimson fill:#B91C1C,stroke:#7F1D1D,color:#FFFFFF,stroke-width:1.5px;
    classDef teal fill:#0F766E,stroke:#115E59,color:#FFFFFF,stroke-width:1.5px;
    classDef amber fill:#B45309,stroke:#78350F,color:#FFFFFF,stroke-width:1.5px;
    classDef emerald fill:#047857,stroke:#065F46,color:#FFFFFF,stroke-width:1.5px;
    classDef purple fill:#6D28D9,stroke:#4C1D95,color:#FFFFFF,stroke-width:1.5px;
```

---

## 3. Real Multi-Country Clinical Datasets and Harmonization

All **52,711 real 12-lead hospital ECGs** are sourced directly from public PhysioNet clinical repositories and harmonized across SCP-ECG (PTB-XL) and SNOMED-CT (PhysioNet CinC 2020/2021 and ECG-Arrhythmia) taxonomies.

| Cohort | Country / Institution | Protocol Role | N Recordings | Evaluable Clinical Classes |
| :--- | :--- | :--- | :---: | :--- |
| **PTB-XL (Train)** | Germany (Schiller AG Centers) | Model Training (Folds 1–8, 15,023 patients) | 17,418 | `NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB` |
| **PTB-XL (Val)** | Germany (Schiller AG Centers) | Early Stopping, Calibration, Thresholds (Fold 9, 1,942 patients) | 2,183 | `NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB` |
| **PTB-XL (Test)** | Germany (Schiller AG Centers) | Held-Out Patient-Disjoint Internal Test (Fold 10, 1,904 patients) | 2,198 | `NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB` |
| **CPSC 2018** | China (11 Clinical Hospitals) | Cold Zero-Shot External Test | 6,877 | `NORM`, `STTC`, `CD`, `AFIB` |
| **CPSC 2018 + Extra** | China (Multi-Hospital, w/ 1,513 MI) | Cold Zero-Shot External Test (All 6 Classes) | 10,328 | `NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB` |
| **Georgia G12EC** | USA (Emory University Hospital) | Cold Zero-Shot External Test | 10,338 | `NORM`, `STTC`, `CD`, `HYP`, `AFIB` |
| **Chapman-Shaoxing** | China (Shaoxing People's Hospital) | Cold Zero-Shot External Test (All 6 Classes) | 10,246 | `NORM`, `MI`, `STTC`, `CD`, `HYP`, `AFIB` |

### Clinical Label Harmonization Safeguards

- **Strict Patient Disjointness:** Automated unit assertions in [tests/test_data_integrity.py](tests/test_data_integrity.py) verify zero patient ID intersection across PTB-XL Train (`15,023`), Val (`1,942`), and Test (`1,904`).
- **Strict `NORM` Definition:** External cohorts frequently attach Sinus Rhythm (`426783006`) alongside concurrent pathologies (e.g., an MI patient in sinus rhythm). In [snomed_mapping.py](src/cardioguard/data/snomed_mapping.py), `NORM` is assigned strictly when Sinus Rhythm is present with **zero** non-benign pathological codes.
- **PTB-XL Rhythm Likelihood Convention:** In PTB-XL `scp_codes`, rhythm statements such as `AFIB` record likelihood `0.0` to denote unspecified certainty (presence without numeric modifier), yielding the exact official `1,514` AFIB recordings (`1,211` train / `151` val / `152` test).
- **Honest Evaluable-Class Masking:** Cohorts are evaluated solely on classes actually annotated by their originating hospitals (e.g., `CPSC 2018` annotated 9 rhythm/conduction/ST classes without `MI` or `HYP`, whereas `CPSC-Extra` adds `1,513` real Chinese MI records; `Georgia G12EC` contains only 7 MI codes out of `10,338` and is evaluated on `NORM`, `STTC`, `CD`, `HYP`, `AFIB`).
- **Physical Millivolt Preservation:** Rather than per-lead z-score normalization (which destroys Sokolow-Lyon / Cornell voltage criteria required to detect `HYP` and ST-elevation height in `MI`), CardioGuard subtracts per-lead median DC offset (zero phase shift) and standardizes by global per-lead training statistics fitted strictly on PTB-XL Folds 1–8.

---

## 4. Stochastic All-Pass Phase Augmentation and Filter Probes

Real-time bedside monitors and ambulance ECG machines apply causal IIR high-pass (`0.5 Hz`) and bandpass (`0.5–40 Hz`) filters to suppress motion drift and powerline interference without buffering future samples. Unlike offline zero-phase filtering (`filtfilt`), causal filters exhibit **frequency-dependent non-linear group delay** $\tau_g(\omega) = -d\phi(\omega)/d\omega$, which shifts low-frequency ST/T components relative to high-frequency QRS spikes.

To eliminate this failure mode without changing network architectures, [phase_aug.py](src/cardioguard/signal/phase_aug.py) implements **Stochastic Rational All-Pass Phase Augmentation (`AP-Aug`)** as a cascade of strictly causal, BIBO-stable 1st-order real and 2nd-order complex-conjugate all-pass sections:

$$H_{\text{AP}}(z) = \prod_{k=1}^{K_1} \frac{-a_k + z^{-1}}{1 - a_k z^{-1}} \cdot \prod_{m=1}^{K_2} \frac{r_m^2 - 2 r_m \cos\theta_m \, z^{-1} + z^{-2}}{1 - 2 r_m \cos\theta_m \, z^{-1} + r_m^2 z^{-2}}$$

Every section satisfies $|H(e^{j\omega})| \equiv 1.000000$ at all frequencies and unity DC gain $H(1) = +1$, allowing exact steady-state left-padding and ultra-fast vectorized FFT application verified to within `2e-4` of time-domain `scipy.signal.sosfilt`. All 12 leads of a recording share the same sampled filter cascade to preserve physical inter-lead phase coherence.

```mermaid
flowchart TD
    IN["Standardized 12-Lead ECG Input<br/>Shape (B, 12, 1000) at 100 Hz"]:::navy

    subgraph AUG["Training-Time Regularizer: AP-Aug (p = 0.85)"]
        direction TB
        S1["Sample K1 in 0..2 First-Order Poles<br/>a in 0.15..0.90 (Low-Freq HPF Dispersion)"]:::teal
        S2["Sample K2 in 1..3 Conjugate Biquads<br/>r in 0.20..0.90, f0 log-uniform 0.5..35 Hz"]:::teal
        S3["Exact Steady-State Left Pad (384 samples)<br/>Vectorized Padded rFFT * H_AP(e^jw) -> irFFT"]:::blue
        S4["Guaranteed |H(f)| == 1.000000<br/>Shared Across All 12 Leads per Patient"]:::indigo
        S1 --> S3
        S2 --> S3
        S3 --> S4
    end

    subgraph PROBES["Evaluation-Time Confound-Decoupling Filter Suite (9 Probes)"]
        direction LR
        PR1["Clean Native<br/>Reference Signal<br/>tau_g = 0 ms"]:::slate
        PR2["Zero-Phase Control<br/>filtfilt 0.5-40 Hz<br/>Magnitude Only, tau_g = 0"]:::blue
        PR3["Causal Hardware<br/>4th-Order sosfilt<br/>0.5 Hz HPF and 0.5-40 Hz"]:::amber
        PR4["Unitary All-Pass Sweep<br/>|H(f)| = 1.000<br/>tau_g = 25, 50, 85, 135 ms"]:::crimson
        PR5["Linear-Phase FIR Control<br/>Pure 135 ms Time Shift<br/>Zero Phase Dispersion"]:::emerald
    end

    IN --> S1
    IN --> S2
    IN --> PR1
    IN --> PR2
    IN --> PR3
    IN --> PR4
    IN --> PR5

    style AUG fill:#F0FDFA,stroke:#0F766E,stroke-width:1.5px,color:#0F2942
    style PROBES fill:#FEF2F2,stroke:#B91C1C,stroke-width:1.5px,color:#0F2942

    classDef navy fill:#0F2942,stroke:#091A2B,color:#FFFFFF,stroke-width:1.5px;
    classDef teal fill:#0F766E,stroke:#115E59,color:#FFFFFF,stroke-width:1.5px;
    classDef blue fill:#1D4ED8,stroke:#1E3A8A,color:#FFFFFF,stroke-width:1.5px;
    classDef indigo fill:#3730A3,stroke:#312E81,color:#FFFFFF,stroke-width:1.5px;
    classDef slate fill:#334155,stroke:#1E293B,color:#FFFFFF,stroke-width:1.5px;
    classDef amber fill:#B45309,stroke:#78350F,color:#FFFFFF,stroke-width:1.5px;
    classDef crimson fill:#B91C1C,stroke:#7F1D1D,color:#FFFFFF,stroke-width:1.5px;
    classDef emerald fill:#047857,stroke:#065F46,color:#FFFFFF,stroke-width:1.5px;
```

---

## 5. Dual-Backbone Deep Architecture and Calibration

To establish a rigorous scientific benchmark, four distinct modeling paradigms are trained strictly on Germany (PTB-XL Folds 1–8) and compared on identical splits:

1. **Classical Physiological Baseline (`LightGBM`, 134 Features):** Domain-engineered per-lead amplitude quantiles/skew/kurtosis, Welch/FFT band-power ratios (`0.5–4 Hz`, `4–15 Hz`, `15–40 Hz`), Sokolow-Lyon & Cornell LVH indices, and composite QRS heart-rate variability (`HR`, `RR_std`, `RR_CV`, `RMSSD`, `pNN50`) in [features.py](src/cardioguard/signal/features.py).
2. **`XResNet1D-SE` Baseline (`2.93M` params, No AP-Aug):** Multi-scale stem (`k = 3, 7, 15`), four Squeeze-and-Excitation residual stages with anti-aliased `AvgPool1d` skip downsampling, and Hybrid `GlobalAvg + GlobalMax + Gated Temporal Attention` pooling ([xresnet1d.py](src/cardioguard/models/xresnet1d.py)). Trained with standard physiological augmentations (gain jitter, mild baseline drift, temporal shift, Gaussian electrode noise) but **no phase augmentation**.
3. **`XResNet1D-SE + AP-Aug` (`2.93M` params, Controlled Ablation):** Identical architecture, seed (`42`), optimizer (`AdamW`), `OneCycleLR` schedule, and physiological augmentations—adding **only** `AP-Aug` (`p = 0.85`).
4. **`SE-InceptionTime-1D + AP-Aug` (`710k` params):** Six residual Squeeze-and-Excitation Inception modules with parallel wide kernels (`k = 5, 11, 21, 41`, covering `50 ms` to `410 ms` per layer) + Hybrid Attention Pooling ([inception1d.py](src/cardioguard/models/inception1d.py)).
5. **CardioGuard Calibrated Ensemble:** Weighted logit fusion (`0.55 * XResNet1D-SE-APAug + 0.45 * SE-Inception1D-APAug`) calibrated via per-class **Temperature Scaling** and high-sensitivity screening thresholds (`MI >= 90%`, `AFIB >= 92%` target sensitivity) fitted strictly on Germany Validation Fold 9 ([calibration.py](src/cardioguard/models/calibration.py)).

```mermaid
flowchart LR
    ECG["12-Lead ECG Tensor<br/>(B, 12, 1000)"]:::navy

    subgraph B1["Backbone A: XResNet1D-SE + AP-Aug (2.93M Params)"]
        direction TB
        X1["Multi-Scale Stem<br/>Parallel k = 3, 7, 15 (30-150 ms)"]:::blue
        X2["4 Residual SE Stages<br/>Anti-Aliased AvgPool Skips"]:::blue
        X3["Hybrid Pool<br/>Avg + Max + Gated Temporal Attn"]:::indigo
        X4["Logits Z_xres (6)<br/>+ Conv Feats + Attn Weights"]:::indigo
        X1 --> X2 --> X3 --> X4
    end

    subgraph B2["Backbone B: SE-InceptionTime-1D + AP-Aug (710k Params)"]
        direction TB
        I1["Temporal Stem<br/>k = 7, stride 2 (50 Hz)"]:::teal
        I2["6 SE-Inception Blocks<br/>Parallel k = 5, 11, 21, 41 + MaxPool"]:::teal
        I3["Hybrid Pool<br/>Avg + Max + Gated Temporal Attn"]:::emerald
        I4["Logits Z_inc (6)"]:::emerald
        I1 --> I2 --> I3 --> I4
    end

    subgraph CAL["Fold-9 Calibration and Clinical Risk Engine"]
        direction TB
        F1["Weighted Logit Fusion<br/>0.55 * Z_xres + 0.45 * Z_inc"]:::purple
        F2["Per-Class Temperature Scaling<br/>Fold-9 NLL Calibration (ECE = 0.0226)"]:::purple
        F3["Clinical Triage Stratifier<br/>STAT / URGENT / ROUTINE + Entropy"]:::crimson
        F4["12-Lead Explainability<br/>Class Temporal CAM + Occlusion Attribution"]:::amber
        F1 --> F2 --> F3
        X4 -. "Features and Occlusion" .-> F4
    end

    ECG --> X1
    ECG --> I1
    X4 --> F1
    I4 --> F1

    style B1 fill:#EFF6FF,stroke:#1D4ED8,stroke-width:1.5px,color:#0F2942
    style B2 fill:#F0FDFA,stroke:#0F766E,stroke-width:1.5px,color:#0F2942
    style CAL fill:#F5F3FF,stroke:#6D28D9,stroke-width:1.5px,color:#0F2942

    classDef navy fill:#0F2942,stroke:#091A2B,color:#FFFFFF,stroke-width:1.5px;
    classDef blue fill:#1D4ED8,stroke:#1E3A8A,color:#FFFFFF,stroke-width:1.5px;
    classDef indigo fill:#3730A3,stroke:#312E81,color:#FFFFFF,stroke-width:1.5px;
    classDef teal fill:#0F766E,stroke:#115E59,color:#FFFFFF,stroke-width:1.5px;
    classDef emerald fill:#047857,stroke:#065F46,color:#FFFFFF,stroke-width:1.5px;
    classDef purple fill:#6D28D9,stroke:#4C1D95,color:#FFFFFF,stroke-width:1.5px;
    classDef crimson fill:#B91C1C,stroke:#7F1D1D,color:#FFFFFF,stroke-width:1.5px;
    classDef amber fill:#B45309,stroke:#78350F,color:#FFFFFF,stroke-width:1.5px;
```

---

## 6. Cross-Country and Phase-Sensitivity Results

All models were trained strictly on PTB-XL Germany Folds 1–8 (`bf16` mixed precision on an Intel Arc 130T 8 GB GPU). Confidence intervals and significance tests use **1,000x paired patient-level bootstrap resampling**.

### 6.1 Cold Zero-Shot Cross-Country Generalization (Clean Native Signals)

| Hospital Cohort | N ECGs | Classical LightGBM (134 Feats) | XResNet1D-SE Baseline | XResNet1D-SE + AP-Aug | SE-Inception1D + AP-Aug | **CardioGuard Ensemble (95% CI)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Germany — PTB-XL Fold 10** | 2,198 | 0.8945 | 0.9336 | 0.9280 | 0.9296 | **0.9323** (0.926–0.939) |
| **China — CPSC 2018 (11 Hosp.)** | 6,877 | 0.8064 | 0.8516 | 0.8538 | 0.8449 | **0.8524** (0.847–0.858) |
| **China — CPSC + Extra (w/ MI)** | 10,328 | 0.8306 | 0.8738 | 0.8714 | 0.8687 | **0.8734** (0.867–0.880) |
| **USA — Georgia G12EC** | 10,338 | 0.8216 | 0.8596 | 0.8531 | 0.8502 | **0.8569** (0.852–0.862) |
| **China — Chapman-Shaoxing** | 10,246 | 0.8638 | 0.8997 | 0.8985 | 0.8943 | **0.9007** (0.888–0.913) |

### 6.2 Confound-Decoupled Unitary Phase Dispersion (`tau_g = 135 ms`, `|H(f)| = 1.0`)

| Hospital Cohort | Baseline Clean | Baseline @ 135 ms (Drop) | AP-Aug Clean | AP-Aug @ 135 ms (Drop) | **Ensemble @ 135 ms** | **Phase-Drop Recovery** | Paired Bootstrap Gain (p-value) | FIR Linear Delay Control |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Germany (PTB-XL Fold 10)** | 0.9336 | 0.7340 (-0.1996) | 0.9280 | 0.9265 (-0.0014) | **0.9306** | **99.3%** | +0.1925 (p = 0.0010) | 0.9338 |
| **China (CPSC 2018)** | 0.8516 | 0.6517 (-0.1999) | 0.8538 | 0.8510 (-0.0027) | **0.8537** | **98.6%** | +0.1993 (p = 0.0010) | 0.8519 |
| **China (CPSC + Extra)** | 0.8738 | 0.7027 (-0.1711) | 0.8714 | 0.8677 (-0.0037) | **0.8715** | **97.9%** | +0.1650 (p = 0.0010) | 0.8739 |
| **USA (Georgia G12EC)** | 0.8596 | 0.6801 (-0.1795) | 0.8531 | 0.8513 (-0.0018) | **0.8566** | **99.0%** | +0.1712 (p = 0.0010) | 0.8593 |
| **China (Chapman-Shaoxing)** | 0.8997 | 0.7296 (-0.1700) | 0.8985 | 0.8961 (-0.0024) | **0.9011** | **98.6%** | +0.1664 (p = 0.0010) | 0.8996 |

### 6.3 Per-Pathology Screening Discrimination (CardioGuard Calibrated Ensemble)

| Screening Target | Clinical Condition | Germany PTB-XL AUROC | Germany Sens / Spec @ Screen Thr | USA Georgia AUROC | China CPSC AUROC | China Chapman AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`NORM`** | Normal ECG | **0.9470** | 85.9% / 87.4% | 0.8471 | 0.9151 | 0.8159 |
| **`MI`** | Myocardial Infarction (Heart Attack) | **0.9098** | 88.4% / 76.2% | *(unannotated)* | *(unannotated)* | **0.9479** |
| **`STTC`** | ST/T-Wave Change (Ischemia / Strain) | **0.9340** | 86.9% / 84.4% | 0.8282 | 0.5712 | 0.8713 |
| **`CD`** | Conduction Disturbance (BBB / AV Block) | **0.9126** | 84.5% / 82.0% | 0.8845 | **0.9391** | 0.8901 |
| **`HYP`** | Ventricular / Atrial Hypertrophy | **0.9082** | 80.2% / 84.3% | 0.8057 | *(unannotated)* | 0.8943 |
| **`AFIB`** | Atrial Fibrillation (Arrhythmia) | **0.9825** | 85.5% / 99.0% | **0.9191** | **0.9841** | **0.9849** |

### Key Scientific Takeaways

1. **Confound Decoupling Verified Across Three Continents:** Applying a pure constant `135 ms` translation (`FIR Linear Delay Control`) causes **0.000** AUROC loss on every cohort, proving that degradation stems from **non-linear phase dispersion**, not temporal shift.
2. **Acute Collapse in Conduction Defects (`CD`) and Heart Attack (`MI`):** Under `135 ms` unitary phase dispersion, Baseline `CD` AUROC drops by **-34.2 pts (Germany)**, **-30.1 pts (China CPSC)**, **-30.7 pts (USA Georgia)**, and **-29.2 pts (China Chapman)**, while `MI` drops **-22.1 to -22.9 pts**. `AP-Aug` holds degradation within **-0.3 to -1.2 pts** across every hospital network.
3. **Diagnostic vs. Monitoring Cutoff Hardware Insight:** Comparing `Zero-Phase 0.5–40 Hz Control` against `Causal 0.5–40 Hz Monitor` cleanly separates magnitude loss from phase distortion: aggressive `0.5 Hz` monitoring cutoffs also attenuate low-frequency ST-segment elevation magnitude, confirming AHA clinical guidelines that diagnostic ischemia telemetry should retain a `0.05 Hz` high-pass cutoff alongside phase-invariant AI models.

### Publication Figures (300 DPI)

<p align="center">
  <img src="reports/figures/fig1_cross_country_generalization.png" alt="Cross-country generalization across Germany, China, and USA" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig2_phase_dispersion_stress_test.png" alt="Phase dispersion stress test sweep from 0 to 135 ms" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig3_pathology_phase_vulnerability.png" alt="Per-pathology phase vulnerability heatmap" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig4_waveform_and_filter_physics.png" alt="Real ECG waveform distortion and filter group delay physics" width="96%" />
</p>

---

## 7. Explainability, Calibration, and Clinical Fairness

- **Post-Hoc Probability Calibration:** Per-class Temperature Scaling fitted strictly on Germany Fold 9 yields held-out Fold 10 **ECE = 0.0226**, aligning predicted probabilities closely with empirical clinical frequencies across all 6 screening targets.
- **Triage Risk Stratification:** Translates calibrated probabilities into actionable emergency routing (`STAT` for high-probability `MI` / `AFIB` / severe `STTC`, `URGENT` for `CD` / `HYP` / borderline findings, and `ROUTINE` for high-confidence `NORM`) accompanied by predictive uncertainty in bits.
- **Demographic and Hardware Fairness Audit:** Performance remains stable across biological sex (Germany Male `0.938` / Female `0.926`; USA Georgia Male `0.851` / Female `0.865`), patient age brackets (`<45`, `45–59`, `60–74`, `75+`), and six distinct Schiller hospital ECG hardware models (`0.906` to `0.950` Macro-AUROC).
- **12-Lead Anatomical Explainability:** Combines class-specific temporal Grad-CAM / CAM salience with anatomical lead attribution, automatically localizing classic clinical territories (for example, Lead `V1` and `V6` for Right Bundle Branch Block in CPSC 2018 and irregular RR gaps in Georgia AFIB).

<p align="center">
  <img src="reports/figures/fig5_roc_and_calibration.png" alt="6-class ROC curves and reliability calibration diagram" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig6_subgroup_fairness_audit.png" alt="Subgroup fairness audit by sex, age, and ECG hardware device" width="96%" />
</p>
<p align="center">
  <img src="reports/figures/fig7_gradcam_clinical_gallery.png" alt="12-lead Grad-CAM and anatomical lead attribution gallery" width="96%" />
</p>

---

## 8. Serverless Production Architecture on Vercel

To deploy full multi-model 12-lead ECG inference on Vercel Fluid Compute without shipping a multi-gigabyte PyTorch runtime, all three trained neural networks are exported to **ONNX** (`max_diff < 4e-6` vs. PyTorch) and served via **`onnxruntime`** alongside a curated `3.35 MB` bundle of **168 real clinical ECGs** spanning Germany, China, and the United States (`app/demo_data/real_cases_bundle.npz`). Training artifacts, raw PyTorch `.pt` files, and README animation assets are stripped from the Vercel bundle via `vercel.json` `excludeFiles`, keeping cold starts near `1.0 s` and live screening latency around `80 ms`.

```mermaid
sequenceDiagram
    autonumber
    box rgba(29,78,216,0.16) Clinical Client
        actor Clinician as Browser Workstation (25 mm/s ECG Canvas)
    end
    box rgba(15,118,110,0.16) Vercel Fluid Compute (Python 3.12)
        participant API as FastAPI (app/main.py)
        participant DSP as SciPy ClinicalFilterSuite
        participant ORT as ONNX Runtime (3 Models + Occlusion)
    end

    Clinician->>API: GET /api/screen (cohort, index, filter_probe / custom_gd_ms)
    rect rgba(217,119,6,0.16)
        API->>DSP: Apply native, causal 0.5-40 Hz, or unitary all-pass cascade
        DSP-->>API: Filtered 12x1000 mV trace + clean reference trace
    end
    rect rgba(109,40,217,0.16)
        API->>ORT: Forward pass: Baseline, AP-Aug (+ feats/attn), Inception1D
        API->>ORT: Batched 12-lead counterfactual occlusion pass (batch = 12)
        ORT-->>API: Logits (parity < 4e-6), temporal CAM, 12-lead attribution
    end
    API->>API: Fold-9 Temperature Scaling + STAT/URGENT/ROUTINE triage
    API-->>Clinician: JSON payload (~80 ms): traces, triage, CAM, model deltas
    Clinician->>Clinician: Render 25 mm/s paper, ghost overlay, Grad-CAM, bars
```

---

## 9. Repository Structure

```text
ECG AI/
├── app/
│   ├── main.py                              # Vercel zero-config FastAPI entrypoint (ONNX Runtime)
│   ├── server.py                            # Local uvicorn alias importing app.main
│   ├── demo_data/
│   │   ├── real_cases_bundle.npz            # 168 REAL clinical ECGs across Germany, China, USA (3.35 MB)
│   │   └── real_cases_meta.json             # Hospital patient metadata & verified diagnoses
│   └── static/
│       ├── index.html                       # 12-Lead ECG workstation, Benchmark explorer & Upload UI
│       ├── styles.css                       # Swiss clinical instrument design system
│       └── app.js                           # Calibrated 25 mm/s HTML5 Canvas plotter & simulator
├── assets/
│   ├── ecg_hero_banner.svg                  # Animated vector telemetry banner
│   ├── phase_dispersion_sweep.gif           # Real-data 0 -> 135 ms phase dispersion animation
│   └── cross_country_triage_tour.gif        # Real-data Germany/China/USA triage tour animation
├── checkpoints/
│   ├── onnx/                                # Cloud ONNX models (Baseline, AP-Aug, Inception1D) + CAM weights
│   ├── *.pt / lightgbm_baseline.joblib      # Full PyTorch & LightGBM research checkpoints
│   ├── *_calibrator.json                    # Fold-9 Temperature Scaling & clinical screening thresholds
│   └── normalization_stats.npz              # PTB-XL Train Folds 1-8 per-lead mean/std
├── reports/
│   ├── figures/fig1..fig7.png               # 300 DPI publication figures
│   └── metrics/                             # full_benchmark.json, training_summary.json, dataset_summary.json
├── scripts/
│   ├── 01_download_data.py                  # Multi-stream HTTP Range PhysioNet downloader
│   ├── 02_preprocess_cohorts.py             # PTB-XL & Chapman-Shaoxing canonical preprocessor
│   ├── 02b_fetch_and_preprocess_georgia_cpsc.py  # Georgia (USA) & CPSC 2018 + Extra (China) fetcher
│   ├── 03_train_classical_baseline.py       # 134-feature LightGBM clinical baseline trainer
│   ├── 04_train_deep_models.py              # XPU/CUDA/CPU bf16 OneCycleLR trainer + Fold-9 calibration
│   ├── 05_evaluate_all.py                   # Multi-country, 9-probe, 1000x bootstrap & fairness suite
│   ├── 06_generate_figures_and_report.py    # 300 DPI figure generator & RESULTS.md compiler
│   ├── 07_export_onnx_and_demo_bundle.py    # ONNX exporter (parity check) & real showcase bundler
│   └── 08_generate_readme_animations.py     # Real-data GIF animation generator
├── src/cardioguard/
│   ├── config.py                            # Clinical taxonomy, paths, canonical 12-lead ordering
│   ├── cloud_inference.py                   # Zero-PyTorch ONNX Runtime engine & CSV/WFDB parser
│   ├── inference.py                         # Full local PyTorch + Grad-CAM engine
│   ├── data/                                # download.py, snomed_mapping.py, preprocess.py, dataset.py
│   ├── signal/                              # phase_aug.py, filter_probes.py, features.py
│   ├── models/                              # xresnet1d.py, inception1d.py, calibration.py, gradcam.py
│   └── evaluation/                          # metrics.py, subgroup.py, plots.py
├── tests/                                   # test_phase_aug.py, test_data_integrity.py, test_models_and_api.py
├── pyproject.toml                           # Lean runtime deps + [train] optional research extras
├── requirements.txt                         # Minimal Vercel Python runtime dependencies
├── vercel.json                              # Fluid Compute config & bundle excludeFiles
└── RESULTS.md                               # Detailed quantitative scientific report
```

---

## 10. Local Installation and Full Reproduction

### 10.1 Quick Launch (Run the Clinical Web Workstation Locally)

Because trained ONNX checkpoints, calibrators, and the 168-patient multi-country real clinical showcase bundle are committed to the repository, you can launch the workstation locally in under 30 seconds without downloading gigabytes of raw datasets:

```bash
uv venv --python 3.12 .venv
# Windows PowerShell
uv pip install --python .venv\Scripts\python.exe -e .
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

### 10.2 Full End-to-End Research Reproduction (All 52,711 Real Clinical ECGs)

Install the training extra plus PyTorch for your accelerator (`xpu` for Intel Arc, `cu124` for NVIDIA CUDA, or default CPU):

```bash
# PyTorch (example: Intel Arc XPU on Windows; replace index-url for CUDA or CPU)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/xpu
uv pip install --python .venv\Scripts\python.exe -e ".[train]"

# 1. Download and preprocess Germany (PTB-XL) and China (Chapman-Shaoxing)
python scripts/01_download_data.py
python scripts/02_preprocess_cohorts.py

# 2. Fetch and preprocess USA (Georgia G12EC) and China (CPSC 2018 + CPSC-Extra)
python scripts/02b_fetch_and_preprocess_georgia_cpsc.py

# 3. Train classical LightGBM baseline & 3 deep ECG models strictly on Germany Folds 1-8
python scripts/03_train_classical_baseline.py
python scripts/04_train_deep_models.py --epochs 22 --batch-size 128 --lr 2.2e-3

# 4. Run full 3-continent, 9-probe, 1000x bootstrap & fairness evaluation suite
python scripts/05_evaluate_all.py

# 5. Regenerate all 7 publication figures, RESULTS.md, ONNX exports, and animations
python scripts/06_generate_figures_and_report.py
python scripts/07_export_onnx_and_demo_bundle.py
python scripts/08_generate_readme_animations.py
```

---

## 11. REST API Reference

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/api/health` | Runtime health check (`onnxruntime`), available cohorts, canonical leads, and sampling rate |
| `GET` | `/api/cohorts` | List real hospital cohorts, all 9 filter probe definitions, and clinical screening classes |
| `GET` | `/api/cases?cohort=ptbxl_test&pathology=MI&limit=36` | Browse real patient records filtered by hospital cohort and verified pathology |
| `GET` | `/api/screen?cohort=georgia&index=0&filter_probe=allpass_135ms` | Run live 3-model inference, filter/phase simulation (`filter_probe` or `custom_gd_ms`), triage, and 12-lead attribution |
| `POST` | `/api/upload` | Screen custom 12-lead ECG uploads (`.csv`, `.npy`, or paired WFDB `.hea` + `.mat`) with live filter stress testing |
| `GET` | `/api/benchmark` | Return full structured cross-country and phase-sensitivity JSON benchmark |
| `GET` | `/api/figures/{filename}` | Serve 300 DPI publication PNG figures |

---

## 12. Automated Verification Suite

Run all 10 automated tests covering exact DSP unitarity (`|H(f)| == 1.0` to `1e-12`), FFT-to-`sosfilt` equivalence (`< 2e-4`), target group delay calibration, Parseval energy preservation, SNOMED/SCP harmonization, zero patient leakage across PTB-XL folds, neural forward/Grad-CAM gradients, calibration monotonicity, and live FastAPI endpoints:

```bash
pytest -v
```

---

## 13. References and Clinical Safety Disclaimer

### Primary Scientific and Data References

1. **Garcia-Casas, A. (October 2026).** *Causal Filter Phase Sensitivity in Deep Electrocardiographic Classifiers: Multi-Cohort Evaluation, Confound Decoupling, and Phase Augmentation.*
2. **Wagner, P., Strodthoff, N., Bousseljot, R.-D., et al. (2020).** *PTB-XL, a large publicly available electrocardiography dataset.* Scientific Data, 7(154). PhysioNet DOI: `10.13026/6sec-a640`.
3. **Strodthoff, N., Wagner, P., Schaeffter, T., & Samek, W. (2021).** *Deep Learning for ECG Analysis: Benchmarks and Insights from PTB-XL.* IEEE Journal of Biomedical and Health Informatics.
4. **Liu, F., et al. (2018).** *An Open Access Database for Evaluating the Algorithms of Electrocardiogram Rhythm and Morphology Abnormality Detection (CPSC 2018).* Journal of Medical Imaging and Health Informatics.
5. **Alday, E. A. P., et al. (2020/2021).** *Classification of 12-Lead ECGs: The PhysioNet/Computing in Cardiology Challenge 2020–2021 (Georgia G12EC, CPSC, Chapman-Shaoxing).* Physiological Measurement.
6. **Zheng, J., et al. (2020).** *A 12-lead electrocardiogram database for arrhythmia research covering more than 10,000 patients (Chapman-Shaoxing).* Scientific Data.

### Clinical Safety Disclaimer

CardioGuard AI is an open-source research and emergency triage decision-support prototype developed for scientific evaluation and educational demonstration. It is **not** an FDA-cleared or CE-marked medical device and must never be used as a standalone diagnostic tool or substitute for clinical evaluation by a licensed physician.

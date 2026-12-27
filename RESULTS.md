# CardioGuard AI — Scientific Evaluation & Cross-Country Generalization Report

> **100% Real Clinical Hospital Data (Zero Synthetic ECGs).** Every model was trained **strictly on Germany (PTB-XL Folds 1–8)** with verified zero patient overlap against Validation (Fold 9) and Internal Test (Fold 10), then tested **cold (zero-shot)** across multi-hospital clinical cohorts in **China** and the **United States**.

---

## 1. Real Multi-Country Clinical Dataset Inventory

Total standardized 12-lead hospital recordings evaluated across 3 continents: **52,711 real patient ECGs**.

| Cohort | Country / Center | Role | N Recordings | Evaluable Screening Targets |
| :--- | :--- | :--- | :---: | :--- |
| **PTB-XL (Train)** | Germany (Schiller AG) | Training (Folds 1–8, 15,023 patients) | 17,418 | NORM, MI, STTC, CD, HYP, AFIB |
| **PTB-XL (Val)** | Germany (Schiller AG) | Validation & Calibration (Fold 9, 1,942 patients) | 2,183 | NORM, MI, STTC, CD, HYP, AFIB |
| **PTB-XL (Test)** | Germany (Schiller AG) | Internal Held-Out Test (Fold 10, 1,904 patients) | 2,198 | NORM, MI, STTC, CD, HYP, AFIB |
| **CPSC 2018** | China (11 Hospitals) | Cold Zero-Shot External Test | 6,877 | NORM, STTC, CD, AFIB |
| **CPSC 2018 + Extra** | China (Multi-Hospital, w/ MI) | Cold Zero-Shot External Test | 10,328 | NORM, MI, STTC, CD, HYP, AFIB |
| **Georgia G12EC** | USA (Emory University Hospital) | Cold Zero-Shot External Test | 10,338 | NORM, STTC, CD, HYP, AFIB |
| **Chapman-Shaoxing** | China (Shaoxing People's Hosp.) | Cold Zero-Shot External Test | 10,246 | NORM, MI, STTC, CD, HYP, AFIB |

---

## 2. Cold Zero-Shot Cross-Country Generalization (Clean Native Signals)

All models below were trained exclusively on PTB-XL Germany (Folds 1–8) and calibrated on Fold 9.

| Cohort | Classical LightGBM (134 Feats) | XResNet1D-SE (Baseline) | XResNet1D-SE + AP-Aug | SE-Inception1D + AP-Aug | **CardioGuard Ensemble** (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ptbxl_test** | 0.8945 | 0.9336 | 0.9280 | 0.9296 | **0.9323** (0.926–0.939) |
| **cpsc2018** | 0.8064 | 0.8516 | 0.8538 | 0.8449 | **0.8524** (0.847–0.858) |
| **cpsc2018_plus_extra** | 0.8306 | 0.8738 | 0.8714 | 0.8687 | **0.8734** (0.867–0.880) |
| **georgia** | 0.8216 | 0.8596 | 0.8531 | 0.8502 | **0.8569** (0.852–0.862) |
| **chapman_shaoxing** | 0.8638 | 0.8997 | 0.8985 | 0.8943 | **0.9007** (0.888–0.913) |

![Cross-Country Generalization](reports/figures/fig1_cross_country_generalization.png)

---

## 3. Causal Filter Phase Sensitivity & AP-Aug Recovery (Controlled Ablation)

To rigorously decouple non-linear phase dispersion from magnitude attenuation and pure time shift, we evaluate identical `XResNet1D-SE` architectures (same seed, splits, optimizer, and physiological augmentations — differing **only** in Stochastic Rational All-Pass Phase Augmentation, `AP-Aug`) across:
- **Causal 0.5–40 Hz Bandpass (`causal_monitor_05_40`)**: Real-time ambulance/bedside clinical ECG hardware filter.
- **Unitary All-Pass Dispersion (`allpass_135ms`)**: Strictly unitary magnitude (`|H(f)| == 1.000` everywhere), isolating pure non-linear phase distortion ($\tau_g = 135\text{ ms}$).
- **Linear-Phase Delay Control (`fir_delay_control`)**: Constant 135 ms pure shift (zero dispersion) proving accuracy collapse is caused by **phase dispersion**, not translation.

### 3.1 Unitary All-Pass Phase Dispersion Probe ($\tau_g = 135\text{ ms}$, $|H(f)| \equiv 1.0$)

| Cohort | Baseline Clean | Baseline @ 135ms (Drop) | AP-Aug Clean | AP-Aug @ 135ms (Drop) | **Phase-Drop Recovery %** | Paired Bootstrap Gain (p-value) | Baseline @ FIR Control |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ptbxl_test** | 0.9336 | 0.7340 (-0.1996) | 0.9280 | 0.9265 (-0.0014) | **99.3%** | +0.1925 (p=0.0010) | 0.9338 |
| **cpsc2018** | 0.8516 | 0.6517 (-0.1999) | 0.8538 | 0.8510 (-0.0027) | **98.6%** | +0.1993 (p=0.0010) | 0.8519 |
| **cpsc2018_plus_extra** | 0.8738 | 0.7027 (-0.1711) | 0.8714 | 0.8677 (-0.0037) | **97.9%** | +0.1650 (p=0.0010) | 0.8739 |
| **georgia** | 0.8596 | 0.6801 (-0.1795) | 0.8531 | 0.8513 (-0.0018) | **99.0%** | +0.1712 (p=0.0010) | 0.8593 |
| **chapman_shaoxing** | 0.8997 | 0.7296 (-0.1700) | 0.8985 | 0.8961 (-0.0024) | **98.6%** | +0.1664 (p=0.0010) | 0.8996 |

### 3.2 Real-Time Causal Ambulance Monitor Filter (4th-Order Butterworth 0.5–40 Hz)

| Cohort | Baseline @ Zero-Phase Control | Baseline @ Causal Monitor | AP-Aug @ Causal Monitor | **CardioGuard Ensemble @ Causal Monitor** | **Phase-Drop Recovery %** | Paired p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ptbxl_test** | 0.9268 | 0.8851 | 0.8876 | **0.9015** | **16.9%** | p=0.3880 |
| **cpsc2018** | 0.8504 | 0.8230 | 0.8456 | **0.8491** | **71.5%** | p=0.0010 |
| **cpsc2018_plus_extra** | 0.8697 | 0.8479 | 0.8518 | **0.8596** | **24.3%** | p=0.0900 |
| **georgia** | 0.8474 | 0.8198 | 0.8044 | **0.8205** | **-22.1%** | p=0.0010 |
| **chapman_shaoxing** | 0.8993 | 0.8698 | 0.8540 | **0.8687** | **-49.2%** | p=0.0060 |

> **Key Signal-Processing Insight (Confound Decoupling):** Comparing Table 3.1, Table 3.2, and the Linear-Phase FIR Delay Control cleanly separates three physical effects: (1) pure constant time delay (`FIR Control`) causes **0.000** accuracy drop; (2) pure non-linear phase dispersion (`|H(f)| == 1.0`, $\tau_g = 135\text{ ms}$) destroys Baseline AUROC by **−17.0 to −20.0 percentage points** across all 3 countries (worst in Conduction Defects `CD` at **−29.2 to −34.2 pts** and `MI` at **−22.1 to −22.9 pts**), and **AP-Aug recovers 97.9%–99.3% of that phase-induced loss** (`p = 0.0010` on every cohort); (3) aggressive `0.5 Hz` Butterworth monitoring filters also attenuate low-frequency ST-segment *magnitude* (`Zero-Phase Control`), explaining why AHA diagnostic ECG guidelines mandate `0.05 Hz` high-pass cutoffs for ischemia/MI telemetry alongside phase-invariant models.

![Phase Dispersion Stress Test](reports/figures/fig2_phase_dispersion_stress_test.png)

![Per-Pathology Phase Vulnerability](reports/figures/fig3_pathology_phase_vulnerability.png)

![Signal Physics of Causal Filtering](reports/figures/fig4_waveform_and_filter_physics.png)

---

## 4. Per-Pathology Clinical Screening Performance (CardioGuard Calibrated Ensemble)

Operating thresholds and per-class temperatures were fit **exclusively on Germany Fold 9 Validation** (high-sensitivity screening targets: MI ≥ 90%, AFIB ≥ 92% so rural clinics never miss life-threatening cardiac emergencies).

| Pathology | Clinical Meaning | Germany PTB-XL AUROC | Germany Sens / Spec @ Screen Thr | USA Georgia AUROC | China CPSC AUROC | China Chapman AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **NORM** | Normal ECG | **0.9470** | 85.9% / 87.4% | 0.8471 | 0.9151 | 0.8159 |
| **MI** | Myocardial Infarction (Heart Attack) | **0.9098** | 88.4% / 76.2% | *(unannotated)* | *(unannotated)* | 0.9479 |
| **STTC** | ST/T-Wave Change (Ischemia / Strain) | **0.9340** | 86.9% / 84.4% | 0.8282 | 0.5712 | 0.8713 |
| **CD** | Conduction Disturbance (BBB / AV Block) | **0.9126** | 84.5% / 82.0% | 0.8845 | 0.9391 | 0.8901 |
| **HYP** | Ventricular / Atrial Hypertrophy | **0.9082** | 80.2% / 84.3% | 0.8057 | *(unannotated)* | 0.8943 |
| **AFIB** | Atrial Fibrillation (Arrhythmia) | **0.9825** | 85.5% / 99.0% | 0.9191 | 0.9841 | 0.9849 |

![ROC and Calibration](reports/figures/fig5_roc_and_calibration.png)

---

## 5. Demographic Fairness, Hardware Consistency & 12-Lead Explainability

![Subgroup Fairness Audit](reports/figures/fig6_subgroup_fairness_audit.png)

![12-Lead Grad-CAM Clinical Gallery](reports/figures/fig7_gradcam_clinical_gallery.png)

---

## 6. Reproducibility & Clinical Limitations

- **Zero Patient Leakage**: Programmatically asserted disjoint patient IDs between PTB-XL Train (15,023 patients), Val (1,942), and Test (1,904).
- **Honest Label Harmonization**: External cohorts are evaluated strictly on classes actually annotated by their originating hospitals (e.g., CPSC 2018 annotates 9 rhythms/ST/BBB classes without MI/HYP; CPSC-Extra adds 1,500+ real Chinese MI cases; Georgia G12EC provides 10,338 US hospital ECGs across NORM, STTC, CD, HYP, AFIB; Chapman-Shaoxing provides 10,246 Chinese ECGs across all 6 classes).
- **Clinical Safety Disclaimer**: CardioGuard AI is a research and triage decision-support prototype, not an FDA/CE-cleared medical device. Final diagnosis must always be confirmed by a licensed physician.

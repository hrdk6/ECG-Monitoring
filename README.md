# CardioGuard AI — Cross-Country, Phase-Invariant 12-Lead Clinical ECG Screening

> **Catch dangerous heart rhythms and heart-attack patterns without a cardiologist on duty — trained strictly on German hospitals, tested cold across China and the United States.**

CardioGuard AI is an end-to-end clinical machine learning system and live 12-lead ECG triage workstation built on **100% real multi-country hospital ECG recordings** (zero synthetic data). It reproduces and operationalizes the October 2026 causal filter phase-sensitivity discovery (*García-Casas, Oct 2026*), demonstrating that real-time ambulance/rural clinic ECG monitor filtering causes severe diagnostic degradation—especially in **Conduction Disturbances (CD)** and **Myocardial Infarction (MI)**—and that **Stochastic Rational All-Pass Phase Augmentation (`AP-Aug`)** recovers the vast majority of that phase-induced accuracy loss while improving cold cross-country generalization.

---

## Key Engineering & Scientific Highlights

- **100% Real Multi-Country Hospital Data (Zero Synthetic Data):**
  - **Germany — PTB-XL v1.0.3 (Training + Val + Internal Test):** 21,799 real 10-second 12-lead hospital ECGs from 18,869 patients, strictly split by official patient-disjoint `strat_fold` (Folds 1–8 Train, Fold 9 Val/Calibration, Fold 10 Held-Out Test — **zero patient overlap verified by pytest**).
  - **China — CPSC 2018 (11 Hospitals) & CPSC-Extra:** 10,330 real multi-hospital clinical 12-lead ECGs tested strictly zero-shot.
  - **USA — Georgia G12EC (Emory University Hospital):** 10,338 real US routine clinical 12-lead ECGs tested strictly zero-shot.
  - **China — Chapman-Shaoxing:** 10,246 real clinical 12-lead ECGs tested strictly zero-shot.
- **6 Clinical Screening Targets:** `NORM` (Normal), `MI` (Heart Attack), `STTC` (ST/T Ischemia), `CD` (Conduction Defects), `HYP` (Hypertrophy), and `AFIB` (Atrial Fibrillation).
- **Exact Unitary Stochastic All-Pass Phase Augmentation (`AP-Aug`):**
  - Vectorized cascades of 1st-order real and 2nd-order complex-conjugate rational all-pass filters satisfying $|H(e^{j\omega})| \equiv 1.000000$ at every frequency (unit-tested against exact time-domain `scipy.signal.sosfilt`).
  - Confound-decoupled stress-test suite comparing **Clean**, **Zero-Phase 0.5–40 Hz Control**, **Causal 0.5 Hz HPF**, **Causal 0.5–40 Hz Ambulance Monitor**, **Unitary All-Pass ($\tau_g = 25, 50, 85, 135\text{ ms}$)**, and **Linear-Phase Constant Delay Control (135 ms)**.
- **Multi-Architecture Benchmark & Clinical Safety:**
  - Classical 134-feature clinical LightGBM baseline vs. `XResNet1D-SE` (Baseline) vs. `XResNet1D-SE + AP-Aug` (identical controlled ablation) vs. `SE-InceptionTime-1D + AP-Aug` vs. **CardioGuard Calibrated Dual-Architecture Ensemble**.
  - Post-hoc per-class **Temperature Scaling** & high-sensitivity screening operating points (`MI ≥ 90%`, `AFIB ≥ 92%` sensitivity) fit strictly on Germany Fold 9 validation.
  - **1,000× Bootstrap 95% CIs**, paired bootstrap significance tests, **Demographic & ECG Hardware Fairness Audit**, and **12-Lead Temporal Grad-CAM + Anatomical Lead Attribution**.
- **Interactive Clinical Triage Workstation (`app/`):**
  - Authentic calibrated `25 mm/s, 10 mm/mV` hospital thermal ECG paper canvas (`3×4` standard leads + `10s` Lead II rhythm strip), live hardware filter & group delay slider showing Baseline degradation vs. AP-Aug stability in real time, Grad-CAM waveform overlay, real patient browser across Germany/China/USA, and custom 12-lead ECG upload (`.csv`, `.npy`, or WFDB `.hea`+`.dat`/`.mat`).

---

## Quickstart

### 1. Install Dependencies
```powershell
uv venv --python 3.12 .venv
# PyTorch (use --index-url https://download.pytorch.org/whl/xpu for Intel Arc GPU, cu124 for NVIDIA, or default CPU)
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/xpu
uv pip install --python .venv\Scripts\python.exe -e .
```

### 2. Run Full Reproducible Pipeline
```powershell
# 1. Download real multi-country cohorts (PTB-XL Germany + Chapman-Shaoxing China)
.\.venv\Scripts\python.exe scripts\01_download_data.py

# 2. Preprocess PTB-XL & Chapman-Shaoxing, and fetch/preprocess Georgia (USA) & CPSC 2018 (China)
.\.venv\Scripts\python.exe scripts\02_preprocess_cohorts.py
.\.venv\Scripts\python.exe scripts\02b_fetch_and_preprocess_georgia_cpsc.py

# 3. Train classical physiological LightGBM baseline & deep ECG models strictly on Germany PTB-XL
.\.venv\Scripts\python.exe scripts\03_train_classical_baseline.py
.\.venv\Scripts\python.exe scripts\04_train_deep_models.py --epochs 35

# 4. Run full cross-country + phase-sensitivity + bootstrap CI + fairness evaluation
.\.venv\Scripts\python.exe scripts\05_evaluate_all.py

# 5. Generate all 7 publication figures & RESULTS.md
.\.venv\Scripts\python.exe scripts\06_generate_figures_and_report.py
```

### 3. Launch the Live Clinical Triage Web Workstation
```powershell
.\.venv\Scripts\uvicorn.exe app.server:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in your browser.

### 4. Run Automated Verification Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Full Scientific Findings

See **[RESULTS.md](RESULTS.md)** for the complete multi-country evaluation tables, 95% bootstrap confidence intervals, paired significance tests, phase-drop recovery curves, calibration diagnostics, fairness audits, and 12-lead Grad-CAM gallery.

> **Clinical Disclaimer:** CardioGuard AI is an open-source research and triage decision-support prototype. It is not a cleared medical device and must not be used as a substitute for qualified physician diagnosis.

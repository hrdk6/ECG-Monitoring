"""Global configuration, clinical taxonomy, and directory paths for CardioGuard AI."""

from __future__ import annotations

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"

# Canonical ECG signal parameters
SAMPLING_RATE: int = 100  # Hz (standard PTB-XL benchmark rate; Nyquist = 50 Hz covers 0.05-40 Hz clinical ECG)
DURATION_SEC: int = 10
SEQ_LEN: int = SAMPLING_RATE * DURATION_SEC  # 1000 samples
NUM_LEADS: int = 12
CLIP_MV: float = 5.0  # Physical ECG saturation clip in millivolts (preserves LVH voltages up to 5 mV)

# Standard clinical 12-lead ordering (all cohorts canonicalized to this exact sequence)
CANONICAL_LEADS: tuple[str, ...] = (
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
)

# 6 Clinical Screening Targets:
# - First 5 are the exact official PTB-XL diagnostic superclasses (directly comparable to literature & Oct 2026 study)
# - 6th is Atrial Fibrillation (AFIB), the most critical urgent rhythm screening target in rural/ambulance triage
CLASS_NAMES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP", "AFIB")
PTBXL_SUPERCLASSES: tuple[str, ...] = ("NORM", "MI", "STTC", "CD", "HYP")
NUM_CLASSES: int = len(CLASS_NAMES)

CLASS_DESCRIPTIONS: dict[str, str] = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction (Heart Attack)",
    "STTC": "ST/T-Wave Change (Ischemia / Strain)",
    "CD": "Conduction Disturbance (BBB / AV Block)",
    "HYP": "Ventricular / Atrial Hypertrophy",
    "AFIB": "Atrial Fibrillation (Arrhythmia)",
}

# Clinical urgency tier mapping for ambulance / rural clinic triage
CLASS_URGENCY: dict[str, str] = {
    "MI": "STAT",
    "AFIB": "STAT",
    "STTC": "URGENT",
    "CD": "URGENT",
    "HYP": "URGENT",
    "NORM": "ROUTINE",
}

# Official PhysioNet open-access archive endpoints (100% real hospital datasets)
PHYSIONET_URLS: dict[str, str] = {
    "ptb_xl": "https://physionet-open.s3.amazonaws.com/ptb-xl/ptb-xl-1.0.3.zip",
    "challenge_2020": "https://physionet.org/content/challenge-2020/get-zip/1.0.2/",
    "ecg_arrhythmia": "https://physionet-open.s3.amazonaws.com/ecg-arrhythmia/ecg-arrhythmia-1.0.0.zip",
}

# Cohort metadata for reporting and UI
COHORT_INFO: dict[str, dict[str, str]] = {
    "ptbxl_test": {
        "name": "PTB-XL Fold 10 (Germany)",
        "country": "Germany",
        "institution": "PTB / Schiller AG Centers",
        "role": "Internal Held-Out Patient-Disjoint Test",
    },
    "cpsc2018": {
        "name": "CPSC 2018 (China, 11 Hospitals)",
        "country": "China",
        "institution": "11 Chinese Clinical Hospitals",
        "role": "Cold Zero-Shot External Test",
    },
    "georgia": {
        "name": "Georgia G12EC (USA)",
        "country": "USA",
        "institution": "Emory University Hospital, Atlanta",
        "role": "Cold Zero-Shot External Test",
    },
    "chapman": {
        "name": "Chapman-Shaoxing & Ningbo (China)",
        "country": "China",
        "institution": "Shaoxing People's & Ningbo First Hospitals",
        "role": "Cold Zero-Shot Large-Scale External Test",
    },
}


def ensure_directories() -> None:
    """Create all project output directories if they do not exist."""
    for d in (
        DATA_DIR,
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        CHECKPOINTS_DIR,
        REPORTS_DIR,
        METRICS_DIR,
        FIGURES_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

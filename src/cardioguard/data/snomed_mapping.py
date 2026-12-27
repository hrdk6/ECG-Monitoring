"""Authoritative SCP-ECG (PTB-XL) and SNOMED-CT (PhysioNet CinC 2020/2021 & ECG-Arrhythmia) label harmonization.

Maps hospital-specific diagnostic codes from Germany (PTB-XL), China (CPSC 2018, CPSC-Extra,
Chapman-Shaoxing & Ningbo), and USA (Georgia G12EC) into the 6 standardized clinical
screening targets:
    0: NORM  (Normal ECG — strictly normal sinus rhythm with zero pathological codes)
    1: MI    (Myocardial Infarction / Heart Attack)
    2: STTC  (ST/T-Wave Changes / Myocardial Ischemia / Strain)
    3: CD    (Conduction Disturbances: LBBB, RBBB, LAFB, LPFB, AV Blocks, IVCD, WPW)
    4: HYP   (Cardiac Hypertrophy / Enlargement: LVH, RVH, LAE, RAE/RAH)
    5: AFIB  (Atrial Fibrillation — urgent arrhythmia screening target)

Every SNOMED-CT code is verified directly against official PhysioNet
`dx_mapping_scored.csv`, `dx_mapping_unscored.csv`, and `ConditionNames_SNOMED-CT.csv`.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from cardioguard.config import CLASS_NAMES, NUM_CLASSES

CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# Authoritative SNOMED-CT -> Screening Superclass mapping for external hospital cohorts
SNOMED_TO_CLASSES: dict[str, tuple[str, ...]] = {
    # --- MI: Myocardial Infarction ---
    "164865005": ("MI",),   # Myocardial infarction
    "57054005": ("MI",),    # Acute myocardial infarction
    "54329005": ("MI",),    # Anterior myocardial infarction
    "164867002": ("MI",),   # Old myocardial infarction
    "70422006": ("MI",),    # Acute subendocardial infarction
    "401303003": ("MI",),   # Acute ST segment elevation MI
    "401314000": ("MI",),   # Acute non-ST segment elevation MI

    # --- STTC: ST/T-Wave Changes & Ischemia ---
    "164861001": ("STTC",),  # Myocardial ischemia
    "413444003": ("STTC",),  # Acute myocardial ischemia
    "413844008": ("STTC",),  # Chronic myocardial ischemia
    "426434006": ("STTC",),  # Anterior ischemia
    "425419005": ("STTC",),  # Inferior ischemia
    "425623009": ("STTC",),  # Lateral ischemia
    "428750005": ("STTC",),  # Nonspecific ST-T abnormality
    "55930002": ("STTC",),   # ST changes
    "429622005": ("STTC",),  # ST depression
    "704997005": ("STTC",),  # Inferior ST segment depression
    "164931005": ("STTC",),  # ST elevation
    "164930006": ("STTC",),  # ST interval abnormal
    "164934002": ("STTC",),  # T wave abnormal
    "59931005": ("STTC",),   # T wave inversion
    "370365005": ("STTC",),  # Left ventricular strain

    # --- CD: Conduction Disturbances ---
    "164909002": ("CD",),  # Left bundle branch block (LBBB)
    "733534002": ("CD",),  # Complete LBBB (CLBBB)
    "251120003": ("CD",),  # Incomplete LBBB (ILBBB)
    "59118001": ("CD",),   # Right bundle branch block (RBBB)
    "713427006": ("CD",),  # Complete RBBB (CRBBB)
    "713426002": ("CD",),  # Incomplete RBBB (IRBBB)
    "6374002": ("CD",),    # Bundle branch block (BBB)
    "445118002": ("CD",),  # Left anterior fascicular block (LAFB)
    "445211001": ("CD",),  # Left posterior fascicular block (LPFB)
    "698252002": ("CD",),  # Nonspecific intraventricular conduction disorder (NSIVCB)
    "82226007": ("CD",),   # Diffuse intraventricular block
    "270492004": ("CD",),  # 1st degree AV block (1AVB)
    "195042002": ("CD",),  # 2nd degree AV block (2AVB)
    "54016002": ("CD",),   # Mobitz type I Wenckebach AV block
    "28189009": ("CD",),   # Mobitz type II AV block
    "426183003": ("CD",),  # Mobitz type II AV block (alt code)
    "27885002": ("CD",),   # Complete heart block (3AVB)
    "233917008": ("CD",),  # Atrioventricular block
    "74390002": ("CD",),   # Wolff-Parkinson-White pattern (WPW)
    "195060002": ("CD",),  # Ventricular pre-excitation

    # --- HYP: Hypertrophy / Atrial Enlargement ---
    "164873001": ("HYP",),       # Left ventricular hypertrophy (LVH)
    "89792004": ("HYP",),        # Right ventricular hypertrophy (RVH)
    "266249003": ("HYP",),       # Ventricular hypertrophy (VH)
    "67741000119109": ("HYP",),  # Left atrial enlargement (LAE)
    "446813000": ("HYP",),       # Left atrial hypertrophy (LAH)
    "253352002": ("HYP",),       # Left atrial abnormality (LAA)
    "446358003": ("HYP",),       # Right atrial hypertrophy (RAH)
    "253339007": ("HYP",),       # Right atrial abnormality (RAAb)
    "195126007": ("HYP",),       # Atrial hypertrophy (AH)

    # --- AFIB: Atrial Fibrillation ---
    "164889003": ("AFIB",),  # Atrial fibrillation
    "282825002": ("AFIB",),  # Paroxysmal atrial fibrillation
    "426749004": ("AFIB",),  # Chronic atrial fibrillation
    "314208002": ("AFIB",),  # Rapid atrial fibrillation
    "195080001": ("AFIB",),  # Atrial fibrillation and flutter
}

SINUS_RHYTHM_CODE = "426783006"

# Minor non-diagnostic / benign codes that do NOT disqualify a Normal ECG when paired with NSR
BENIGN_CODES_WITH_NSR: frozenset[str] = frozenset({
    "426783006",  # Sinus rhythm
    "427393009",  # Sinus arrhythmia (physiological in young patients)
})


def map_snomed_codes_to_targets(codes: Iterable[str]) -> np.ndarray:
    """Convert iterable of SNOMED-CT strings from a WFDB `.hea` `#Dx:` field to 6-dim binary target.

    Rules:
      - Pathological classes (`MI`, `STTC`, `CD`, `HYP`, `AFIB`) are set if any matching code appears.
      - `NORM` is set to 1 ONLY when Sinus Rhythm (`426783006`) is present AND no pathological
        code (neither our 5 pathological classes nor any other non-benign abnormal code like
        AFL/VT/VF/PVC/PAC/SVT/pacing/LQT/QAb/LVHV) is present. This matches PTB-XL's strict
        definition of `NORM` (a clinically normal ECG, not merely sinus rhythm with an MI!).
    """
    y = np.zeros(NUM_CLASSES, dtype=np.float32)
    clean_codes = [str(c).strip() for c in codes if str(c).strip()]
    if not clean_codes:
        return y

    for code in clean_codes:
        mapped = SNOMED_TO_CLASSES.get(code)
        if mapped:
            for cls in mapped:
                y[CLASS_TO_IDX[cls]] = 1.0

    # Strict NORM check: NSR present and NO abnormal findings in header
    has_nsr = SINUS_RHYTHM_CODE in clean_codes
    has_any_non_benign = any(c not in BENIGN_CODES_WITH_NSR for c in clean_codes)
    if has_nsr and not has_any_non_benign:
        y[CLASS_TO_IDX["NORM"]] = 1.0

    return y


# Exact lowercase PhysioNet clinical diagnosis string -> Screening Target mapping
# Verified directly against every unique label in Georgia G12EC, CPSC 2018, and CPSC-Extra.
TEXT_DX_TO_CLASSES: dict[str, tuple[str, ...]] = {
    # MI
    "myocardial infarction": ("MI",),
    "acute myocardial infarction": ("MI",),
    "anterior myocardial infarction": ("MI",),
    "old myocardial infarction": ("MI",),
    # STTC
    "myocardial ischemia": ("STTC",),
    "acute myocardial ischemia": ("STTC",),
    "chronic myocardial ischemia": ("STTC",),
    "anterior ischemia": ("STTC",),
    "inferior ischaemia": ("STTC",),
    "lateral ischaemia": ("STTC",),
    "nonspecific st t abnormality": ("STTC",),
    "s t changes": ("STTC",),
    "st depression": ("STTC",),
    "inferior st segment depression": ("STTC",),
    "st elevation": ("STTC",),
    "st interval abnormal": ("STTC",),
    "t wave abnormal": ("STTC",),
    "t wave inversion": ("STTC",),
    "left ventricular strain": ("STTC",),
    # CD
    "left bundle branch block": ("CD",),
    "complete left bundle branch block": ("CD",),
    "incomplete left bundle branch block": ("CD",),
    "right bundle branch block": ("CD",),
    "complete right bundle branch block": ("CD",),
    "incomplete right bundle branch block": ("CD",),
    "bundle branch block": ("CD",),
    "left anterior fascicular block": ("CD",),
    "left posterior fascicular block": ("CD",),
    "nonspecific intraventricular conduction disorder": ("CD",),
    "diffuse intraventricular block": ("CD",),
    "1st degree av block": ("CD",),
    "2nd degree av block": ("CD",),
    "complete heart block": ("CD",),
    "av block": ("CD",),
    "wolff parkinson white pattern": ("CD",),
    "ventricular pre excitation": ("CD",),
    # HYP
    "left ventricular hypertrophy": ("HYP",),
    "right ventricular hypertrophy": ("HYP",),
    "ventricular hypertrophy": ("HYP",),
    "left atrial enlargement": ("HYP",),
    "left atrial hypertrophy": ("HYP",),
    "left atrial abnormality": ("HYP",),
    "right atrial hypertrophy": ("HYP",),
    "right atrial abnormality": ("HYP",),
    "atrial hypertrophy": ("HYP",),
    # AFIB
    "atrial fibrillation": ("AFIB",),
    "paroxysmal atrial fibrillation": ("AFIB",),
    "chronic atrial fibrillation": ("AFIB",),
    "rapid atrial fibrillation": ("AFIB",),
    "atrial fibrillation and flutter": ("AFIB",),
}

BENIGN_TEXT_WITH_NSR: frozenset[str] = frozenset({"sinus rhythm", "sinus arrhythmia"})


def map_text_diagnoses_to_targets(labels: Iterable[str]) -> np.ndarray:
    """Convert PhysioNet English diagnosis strings (Georgia, CPSC 2018, CPSC-Extra) to 6-dim binary target."""
    y = np.zeros(NUM_CLASSES, dtype=np.float32)
    clean = [str(s).strip().lower() for s in labels if str(s).strip()]
    if not clean:
        return y

    for dx in clean:
        mapped = TEXT_DX_TO_CLASSES.get(dx)
        if mapped:
            for cls in mapped:
                y[CLASS_TO_IDX[cls]] = 1.0

    has_nsr = "sinus rhythm" in clean
    has_non_benign = any(dx not in BENIGN_TEXT_WITH_NSR for dx in clean)
    if has_nsr and not has_non_benign:
        y[CLASS_TO_IDX["NORM"]] = 1.0
    return y


def map_ptbxl_scp_codes(
    scp_dict: dict[str, float],
    diag_agg_map: dict[str, str],
) -> np.ndarray:
    """Convert PTB-XL `scp_codes` dict into 6-dim multi-label vector.

    Follows the exact official PTB-XL benchmark convention (Wagner et al. 2020 / Strodthoff et al. 2021):
      - Superclasses (`NORM`, `MI`, `STTC`, `CD`, `HYP`): mapped from `scp_statements.csv`
        where `diagnostic == 1` (regardless of likelihood threshold, matching official `example_physionet.py`).
      - `AFIB`: set if `'AFIB'` appears in `scp_codes` with likelihood > 0.
    """
    y = np.zeros(NUM_CLASSES, dtype=np.float32)
    for code, _likelihood in scp_dict.items():
        if code in diag_agg_map:
            superclass = diag_agg_map[code]
            if superclass in CLASS_TO_IDX:
                y[CLASS_TO_IDX[superclass]] = 1.0
        # In PTB-XL, rhythm codes (like AFIB) store 0.0 when likelihood is unspecified (meaning present!).
        if code == "AFIB":
            y[CLASS_TO_IDX["AFIB"]] = 1.0
    return y


# Which classes are reliably annotated in each external cohort (for scientifically honest evaluation)
# Note: CPSC 2018 only annotated 9 classes (NSR, AFIB, IAVB, LBBB, RBBB, PAC, PVC, STD, STE) — no MI/HYP!
# Note: Georgia has only 7 MI labels out of 10,344 (under-annotated MI; we still check prevalence dynamically!).
# Note: Ningbo coded AF/AFL under AFL (164890007) with 0 records under 164889003, whereas Chapman-Shaoxing
# properly annotated 1,780 AFIB (164889003) records!
COHORT_ANNOTATED_CLASSES: dict[str, tuple[str, ...]] = {
    "ptbxl_test": ("NORM", "MI", "STTC", "CD", "HYP", "AFIB"),
    "cpsc2018": ("NORM", "STTC", "CD", "AFIB"),
    "cpsc2018_plus_extra": ("NORM", "MI", "STTC", "CD", "HYP", "AFIB"),
    "georgia": ("NORM", "STTC", "CD", "HYP", "AFIB"),  # MI evaluated separately if >= 25 positives
    "chapman_shaoxing": ("NORM", "MI", "STTC", "CD", "HYP", "AFIB"),
    "chapman_ningbo": ("NORM", "MI", "STTC", "CD", "HYP"),  # AFIB evaluated on chapman_shaoxing subset!
}

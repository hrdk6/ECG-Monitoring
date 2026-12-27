"""Data integrity tests: zero patient leakage, canonical leads, finite mV signals, exact labels."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cardioguard.config import CLASS_NAMES, CLIP_MV, NUM_LEADS, PROCESSED_DATA_DIR, SEQ_LEN
from cardioguard.data.snomed_mapping import (
    map_snomed_codes_to_targets,
    map_text_diagnoses_to_targets,
)


def test_snomed_and_text_harmonization_consistency() -> None:
    """Strict NORM requires Sinus Rhythm with zero pathological codes."""
    y_norm = map_snomed_codes_to_targets(["426783006"])
    assert y_norm[CLASS_NAMES.index("NORM")] == 1.0
    assert y_norm.sum() == 1.0

    # Sinus rhythm + MI must NOT be labeled NORM!
    y_mi_sr = map_snomed_codes_to_targets(["426783006", "164865005"])
    assert y_mi_sr[CLASS_NAMES.index("MI")] == 1.0
    assert y_mi_sr[CLASS_NAMES.index("NORM")] == 0.0

    # Text harmonization matches SNOMED logic identically
    y_txt = map_text_diagnoses_to_targets(["sinus rhythm", "left bundle branch block", "atrial fibrillation"])
    assert y_txt[CLASS_NAMES.index("NORM")] == 0.0
    assert y_txt[CLASS_NAMES.index("CD")] == 1.0
    assert y_txt[CLASS_NAMES.index("AFIB")] == 1.0


def test_ptbxl_zero_patient_leakage_and_tensor_integrity() -> None:
    """Verify strict patient-disjointness across PTB-XL Train / Val / Test splits."""
    if not (PROCESSED_DATA_DIR / "ptbxl_train_meta.parquet").exists():
        pytest.skip("PTB-XL not preprocessed yet")

    m_tr = pd.read_parquet(PROCESSED_DATA_DIR / "ptbxl_train_meta.parquet")
    m_va = pd.read_parquet(PROCESSED_DATA_DIR / "ptbxl_val_meta.parquet")
    m_te = pd.read_parquet(PROCESSED_DATA_DIR / "ptbxl_test_meta.parquet")

    p_tr = set(m_tr["patient_id"].dropna())
    p_va = set(m_va["patient_id"].dropna())
    p_te = set(m_te["patient_id"].dropna())

    assert p_tr.isdisjoint(p_va), "Patient leakage between PTB-XL train and val!"
    assert p_tr.isdisjoint(p_te), "Patient leakage between PTB-XL train and test!"
    assert p_va.isdisjoint(p_te), "Patient leakage between PTB-XL val and test!"

    # Verify exact fold segregation
    assert set(m_tr["strat_fold"].unique()).issubset({1, 2, 3, 4, 5, 6, 7, 8})
    assert set(m_va["strat_fold"].unique()) == {9}
    assert set(m_te["strat_fold"].unique()) == {10}

    # Verify AFIB was properly extracted (~1,514 total across PTB-XL)
    total_afib = int(m_tr["y_AFIB"].sum() + m_va["y_AFIB"].sum() + m_te["y_AFIB"].sum())
    assert total_afib >= 1450, f"Unexpectedly low AFIB count: {total_afib}"

    # Verify waveform tensor shapes, finiteness, and physical mV bounds
    X_te = np.load(PROCESSED_DATA_DIR / "ptbxl_test_X.npy", mmap_mode="r")
    assert X_te.shape[1:] == (NUM_LEADS, SEQ_LEN)
    sample = np.asarray(X_te[:256], dtype=np.float32)
    assert np.isfinite(sample).all()
    assert float(np.max(np.abs(sample))) <= CLIP_MV + 1e-2

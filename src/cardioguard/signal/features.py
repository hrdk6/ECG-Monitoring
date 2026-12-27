"""Classical physiological ECG feature extractor for honest LightGBM baseline comparison.

Extracts 116 domain-engineered cardiology features per 12-lead ECG:
  - Per-lead morphological voltage statistics (std, IQR, p98, p02, peak-to-peak amplitude,
    skewness, kurtosis, RMS energy) -> captures LVH voltage, ST shift, bundle branch width
  - Per-lead frequency band power ratios (0.5-4 Hz T/ST band, 4-15 Hz QRS core, 15-40 Hz
    sharp QRS notches) -> captures conduction defects & repolarization
  - Rhythm / Heart-Rate Variability (HRV) features from Lead II R-peak detection (mean HR,
    RR mean, RR std, RMSSD, pNN50, RR coefficient of variation) -> critical for AFIB!
  - Sokolow-Lyon & Cornell LVH voltage proxies (|S_V1| + R_V5/V6, R_aVL + |S_V3|) -> HYP!
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sp_signal
from scipy import stats

from cardioguard.config import CANONICAL_LEADS, SAMPLING_RATE


def extract_ecg_features_single(x_mv: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """Extract 1D clinical feature vector from a single (12, 1000) ECG in millivolts."""
    x = np.asarray(x_mv, dtype=np.float32)
    feats: list[float] = []

    # 1) Per-lead time-domain morphological features (12 * 7 = 84 features)
    q02 = np.percentile(x, 2, axis=-1)
    q25 = np.percentile(x, 25, axis=-1)
    q75 = np.percentile(x, 75, axis=-1)
    q98 = np.percentile(x, 98, axis=-1)
    std = np.std(x, axis=-1)
    p2p = q98 - q02
    iqr = q75 - q25
    skew = stats.skew(x, axis=-1, nan_policy="omit")
    kurt = stats.kurtosis(x, axis=-1, nan_policy="omit")
    # Clean any constant-lead NaNs
    skew = np.nan_to_num(skew, nan=0.0, posinf=0.0, neginf=0.0)
    kurt = np.nan_to_num(kurt, nan=0.0, posinf=0.0, neginf=0.0)
    feats.extend(std.tolist())
    feats.extend(p2p.tolist())
    feats.extend(iqr.tolist())
    feats.extend(q98.tolist())
    feats.extend(q02.tolist())
    feats.extend(skew.tolist())
    feats.extend(kurt.tolist())

    # 2) Per-lead spectral band ratios via fast rFFT (12 * 3 = 36 features)
    spec = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / fs)
    total_pow = np.sum(spec[:, (freqs >= 0.5) & (freqs <= 45.0)], axis=-1) + 1e-8
    low_pow = np.sum(spec[:, (freqs >= 0.5) & (freqs < 4.0)], axis=-1) / total_pow
    qrs_pow = np.sum(spec[:, (freqs >= 4.0) & (freqs < 15.0)], axis=-1) / total_pow
    hi_pow = np.sum(spec[:, (freqs >= 15.0) & (freqs <= 40.0)], axis=-1) / total_pow
    feats.extend(low_pow.tolist())
    feats.extend(qrs_pow.tolist())
    feats.extend(hi_pow.tolist())

    # 3) Clinical ECG voltage indices (Sokolow-Lyon, Cornell, frontal/precordial ratios) (6 features)
    idx = {name: i for i, name in enumerate(CANONICAL_LEADS)}
    s_v1 = abs(float(q02[idx["V1"]]))
    r_v5 = max(float(q98[idx["V5"]]), 0.0)
    r_v6 = max(float(q98[idx["V6"]]), 0.0)
    r_avl = max(float(q98[idx["aVL"]]), 0.0)
    s_v3 = abs(float(q02[idx["V3"]]))
    sokolow_lyon = s_v1 + max(r_v5, r_v6)
    cornell = r_avl + s_v3
    r_v1 = max(float(q98[idx["V1"]]), 0.0)
    v1_rs_ratio = r_v1 / (s_v1 + 0.05)
    limb_energy = float(np.mean(std[:6]))
    precord_energy = float(np.mean(std[6:]))
    v1_v6_corr = float(np.corrcoef(x[idx["V1"]], x[idx["V6"]])[0, 1]) if std[idx["V1"]] > 1e-5 and std[idx["V6"]] > 1e-5 else 0.0
    feats.extend([sokolow_lyon, cornell, v1_rs_ratio, limb_energy, precord_energy, v1_v6_corr])

    # 4) Rhythm / HRV features from composite QRS energy envelope (8 features — strong AFIB detector!)
    # Bandpass 5-25 Hz across Lead II, V1, V5 to isolate QRS complexes robustly
    qrs_leads = x[[idx["II"], idx["V1"], idx["V5"]]]
    # Simple 1st-difference squared energy envelope (zero filter delay issues, ultra-fast)
    diff_sq = np.mean(np.diff(qrs_leads, axis=-1) ** 2, axis=0)
    kernel = np.ones(int(0.08 * fs), dtype=np.float32) / max(1, int(0.08 * fs))
    env = np.convolve(diff_sq, kernel, mode="same")
    thr = float(np.percentile(env, 75)) + 0.25 * float(np.max(env) - np.percentile(env, 75))
    peaks, _ = sp_signal.find_peaks(env, distance=int(0.28 * fs), height=max(thr, 1e-5))
    if len(peaks) >= 3:
        rr = np.diff(peaks).astype(np.float32) / fs  # seconds
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
        rr_cv = rr_std / (rr_mean + 1e-6)
        rr_diff = np.abs(np.diff(rr))
        rmssd = float(np.sqrt(np.mean(rr_diff ** 2)))
        pnn50 = float(np.mean(rr_diff > 0.05))
        hr_bpm = 60.0 / max(rr_mean, 0.2)
        rr_iqr = float(np.percentile(rr, 75) - np.percentile(rr, 25))
        n_beats = float(len(peaks))
    else:
        rr_mean, rr_std, rr_cv, rmssd, pnn50, hr_bpm, rr_iqr, n_beats = (
            0.85, 0.0, 0.0, 0.0, 0.0, 70.0, 0.0, float(len(peaks))
        )
    feats.extend([hr_bpm, rr_mean, rr_std, rr_cv, rmssd, pnn50, rr_iqr, n_beats])

    out = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def extract_ecg_features_batch(X_mv: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """Extract clinical tabular features for an array of ECGs `(N, 12, 1000)` -> `(N, 134)`."""
    n = len(X_mv)
    first = extract_ecg_features_single(X_mv[0], fs=fs)
    out = np.empty((n, len(first)), dtype=np.float32)
    out[0] = first
    for i in range(1, n):
        out[i] = extract_ecg_features_single(X_mv[i], fs=fs)
    return out

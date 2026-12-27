"""Clinical ECG hardware filter & phase-dispersion stress-test probes.

Implements a complete confound-decoupling evaluation suite to quantify real-world
ECG machine filter sensitivity:
  1. `clean`: Native standardized ECG recording.
  2. `zero_phase_monitor`: Zero-phase (`sosfiltfilt`) 0.5-40 Hz 4th-order Butterworth bandpass
     (magnitude attenuation WITHOUT phase distortion -> decouples magnitude from phase!).
  3. `causal_monitor_05_40`: Causal (`sosfilt`) 4th-order Butterworth 0.5-40 Hz bandpass
     (exact real-time ambulance / bedside clinical ECG monitor hardware response!).
  4. `causal_hpf_05`: Causal 4th-order Butterworth 0.5 Hz high-pass baseline filter
     (most common real-world hardware phase distortion affecting ST segment & QRS!).
  5. `allpass_25ms` / `allpass_50ms` / `allpass_85ms` / `allpass_135ms`:
     Unitary rational all-pass phase dispersion probes (|H(f)| == 1.0 everywhere, zero
     magnitude attenuation, calibrated peak group delay tau_g from 25 ms to 135 ms).
  6. `fir_delay_control`: Constant linear-phase pure time delay (shift matching peak tau_g
     of allpass_135ms, ZERO phase dispersion -> proves degradation is from non-linear
     phase dispersion, NOT simple translation!).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import signal

from cardioguard.config import SAMPLING_RATE
from cardioguard.signal.phase_aug import (
    AllPassSection,
    apply_allpass_sosfilt,
    cascade_group_delay_ms,
    design_target_group_delay_probe,
)


@dataclass(frozen=True)
class FilterProbeSpec:
    """Metadata describing a clinical filter or phase probe."""

    name: str
    display_name: str
    category: str  # "clean", "magnitude_control", "causal_hardware", "allpass_phase", "delay_control"
    peak_group_delay_ms: float
    unitary_magnitude: bool
    description: str


def _sosfilt_steady_state(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Causal IIR filter with steady-state initial conditions along last axis."""
    x64 = np.asarray(x, dtype=np.float64)
    zi_unit = signal.sosfilt_zi(sos)
    lead_shape = x64.shape[:-1]
    x0 = x64[..., :1]
    zi = zi_unit.reshape((sos.shape[0],) + (1,) * len(lead_shape) + (2,)) * x0[None, ..., :]
    y, _ = signal.sosfilt(sos, x64, axis=-1, zi=zi)
    return y.astype(np.float32)


def _design_causal_hpf(cutoff_hz: float = 0.5, order: int = 4, fs: float = SAMPLING_RATE) -> np.ndarray:
    return signal.butter(order, cutoff_hz / (0.5 * fs), btype="highpass", output="sos")


def _design_causal_bandpass(
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
    fs: float = SAMPLING_RATE,
) -> np.ndarray:
    return signal.butter(order, [low_hz / (0.5 * fs), high_hz / (0.5 * fs)], btype="bandpass", output="sos")


def _sos_group_delay_samples(sos: np.ndarray, w_or_n: int = 2048, fs: float = SAMPLING_RATE) -> tuple[np.ndarray, np.ndarray]:
    """Numerically exact group delay of an SOS cascade (avoids f=0 high-pass pole singularity)."""
    import warnings

    freqs = np.linspace(0.05, 0.5 * fs, w_or_n)
    total_gd = np.zeros_like(freqs, dtype=np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for row in sos:
            _, gd = signal.group_delay((row[:3], row[3:]), w=freqs, fs=fs)
            total_gd += gd
    return freqs, total_gd


def compute_sos_peak_group_delay_ms(sos: np.ndarray, fs: float = SAMPLING_RATE) -> float:
    """Estimate peak group delay (ms) in the 0.5-40 Hz clinical ECG band for an SOS filter."""
    w, gd = _sos_group_delay_samples(sos, w_or_n=2048, fs=fs)
    mask = (w >= 0.5) & (w <= min(40.0, 0.45 * fs))
    return float(np.max(gd[mask]) / fs * 1000.0)


def apply_linear_delay_control(x: np.ndarray, delay_ms: float = 135.0, fs: float = SAMPLING_RATE) -> np.ndarray:
    """Pure linear-phase constant delay (zero dispersion, |H(f)|=1) matching peak tau_g."""
    shift = int(round((delay_ms / 1000.0) * fs))
    if shift <= 0:
        return x.astype(np.float32, copy=True)
    out = np.empty_like(x, dtype=np.float32)
    out[..., :shift] = x[..., :1]
    out[..., shift:] = x[..., :-shift]
    return out


class ClinicalFilterSuite:
    """Registry of calibrated filter probes for cross-country stress testing & live UI simulation."""

    def __init__(self, fs: float = SAMPLING_RATE) -> None:
        self.fs = float(fs)
        self._sos_hpf = _design_causal_hpf(0.5, order=4, fs=self.fs)
        self._sos_bp = _design_causal_bandpass(0.5, 40.0, order=4, fs=self.fs)
        self._sos_bp_half = _design_causal_bandpass(0.5, 40.0, order=2, fs=self.fs)

        self._ap_sections: dict[str, list[AllPassSection]] = {
            "allpass_25ms": design_target_group_delay_probe(25.0, fs=self.fs, center_freq_hz=2.5),
            "allpass_50ms": design_target_group_delay_probe(50.0, fs=self.fs, center_freq_hz=2.5),
            "allpass_85ms": design_target_group_delay_probe(85.0, fs=self.fs, center_freq_hz=2.5),
            "allpass_135ms": design_target_group_delay_probe(135.0, fs=self.fs, center_freq_hz=2.5),
        }

        hpf_gd = compute_sos_peak_group_delay_ms(self._sos_hpf, fs=self.fs)
        bp_gd = compute_sos_peak_group_delay_ms(self._sos_bp, fs=self.fs)

        self.specs: dict[str, FilterProbeSpec] = {
            "clean": FilterProbeSpec(
                name="clean",
                display_name="Clean (Native Signal)",
                category="clean",
                peak_group_delay_ms=0.0,
                unitary_magnitude=True,
                description="Standardized clinical 12-lead ECG without additional hardware filtering.",
            ),
            "zero_phase_monitor": FilterProbeSpec(
                name="zero_phase_monitor",
                display_name="Zero-Phase 0.5-40 Hz (Control)",
                category="magnitude_control",
                peak_group_delay_ms=0.0,
                unitary_magnitude=False,
                description="Forward-backward zero-phase 0.5-40 Hz Butterworth (same magnitude cutoff, zero phase distortion).",
            ),
            "causal_hpf_05": FilterProbeSpec(
                name="causal_hpf_05",
                display_name="Causal 0.5 Hz HPF (Monitor)",
                category="causal_hardware",
                peak_group_delay_ms=round(hpf_gd, 1),
                unitary_magnitude=False,
                description="Real-time 4th-order causal Butterworth 0.5 Hz baseline high-pass filter.",
            ),
            "causal_monitor_05_40": FilterProbeSpec(
                name="causal_monitor_05_40",
                display_name="Causal 0.5-40 Hz Bandpass (Ambulance)",
                category="causal_hardware",
                peak_group_delay_ms=round(bp_gd, 1),
                unitary_magnitude=False,
                description="Real-time 4th-order causal Butterworth 0.5-40 Hz clinical telemetry filter.",
            ),
            "allpass_25ms": FilterProbeSpec(
                name="allpass_25ms",
                display_name="All-Pass Dispersion (25 ms)",
                category="allpass_phase",
                peak_group_delay_ms=25.0,
                unitary_magnitude=True,
                description="Unitary all-pass cascade (|H(f)|=1) with mild 25 ms peak group delay.",
            ),
            "allpass_50ms": FilterProbeSpec(
                name="allpass_50ms",
                display_name="All-Pass Dispersion (50 ms)",
                category="allpass_phase",
                peak_group_delay_ms=50.0,
                unitary_magnitude=True,
                description="Unitary all-pass cascade (|H(f)|=1) with moderate 50 ms peak group delay.",
            ),
            "allpass_85ms": FilterProbeSpec(
                name="allpass_85ms",
                display_name="All-Pass Dispersion (85 ms)",
                category="allpass_phase",
                peak_group_delay_ms=85.0,
                unitary_magnitude=True,
                description="Unitary all-pass cascade (|H(f)|=1) with strong 85 ms peak group delay.",
            ),
            "allpass_135ms": FilterProbeSpec(
                name="allpass_135ms",
                display_name="All-Pass Dispersion (135 ms)",
                category="allpass_phase",
                peak_group_delay_ms=135.0,
                unitary_magnitude=True,
                description="Severe unitary all-pass dispersion probe (|H(f)|=1, tau_g = 135 ms, Oct 2026 benchmark).",
            ),
            "fir_delay_control": FilterProbeSpec(
                name="fir_delay_control",
                display_name="Linear-Phase Delay Control (135 ms)",
                category="delay_control",
                peak_group_delay_ms=135.0,
                unitary_magnitude=True,
                description="Pure constant 135 ms time shift (zero dispersion) proving collapse is due to non-linear phase.",
            ),
        }

    def probe_names(self) -> list[str]:
        return list(self.specs.keys())

    def get_allpass_sections(self, probe_name: str) -> list[AllPassSection]:
        return self._ap_sections.get(probe_name, [])

    def frequency_diagnostics(self, probe_name: str, n_freqs: int = 512) -> dict[str, np.ndarray]:
        """Return frequency (Hz), magnitude |H(f)|, and group delay tau_g(f) in ms for plotting."""
        if probe_name == "clean":
            f = np.linspace(0.0, 0.5 * self.fs, n_freqs)
            return {"freq_hz": f, "magnitude": np.ones_like(f), "group_delay_ms": np.zeros_like(f)}
        if probe_name == "fir_delay_control":
            f = np.linspace(0.0, 0.5 * self.fs, n_freqs)
            return {"freq_hz": f, "magnitude": np.ones_like(f), "group_delay_ms": np.full_like(f, 135.0)}
        if probe_name in self._ap_sections:
            secs = self._ap_sections[probe_name]
            f, gd = cascade_group_delay_ms(secs, fs=self.fs, n_freqs=n_freqs)
            return {"freq_hz": f, "magnitude": np.ones_like(f), "group_delay_ms": gd}
        if probe_name == "zero_phase_monitor":
            w, h = signal.sosfreqz(self._sos_bp_half, worN=n_freqs, fs=self.fs)
            return {"freq_hz": w, "magnitude": np.abs(h) ** 2, "group_delay_ms": np.zeros_like(w)}
        sos = self._sos_hpf if probe_name == "causal_hpf_05" else self._sos_bp
        w, h = signal.sosfreqz(sos, worN=n_freqs, fs=self.fs)
        _, gd = _sos_group_delay_samples(sos, w_or_n=n_freqs, fs=self.fs)
        return {
            "freq_hz": w,
            "magnitude": np.abs(h),
            "group_delay_ms": (gd / self.fs) * 1000.0,
        }

    def apply(self, x: np.ndarray, probe_name: str) -> np.ndarray:
        """Apply named filter probe along the last axis of signal array `(..., T)`."""
        if probe_name == "clean":
            return np.asarray(x, dtype=np.float32)
        if probe_name == "zero_phase_monitor":
            # Forward-backward 2nd-order Butterworth matches 4th-order magnitude response with 0 phase
            y = signal.sosfiltfilt(self._sos_bp_half, np.asarray(x, dtype=np.float64), axis=-1)
            return y.astype(np.float32)
        if probe_name == "causal_hpf_05":
            return _sosfilt_steady_state(self._sos_hpf, x)
        if probe_name == "causal_monitor_05_40":
            return _sosfilt_steady_state(self._sos_bp, x)
        if probe_name in self._ap_sections:
            return apply_allpass_sosfilt(x, self._ap_sections[probe_name], steady_state=True)
        if probe_name == "fir_delay_control":
            return apply_linear_delay_control(x, delay_ms=135.0, fs=self.fs)
        raise KeyError(f"Unknown clinical filter probe: {probe_name}")

    def apply_custom_allpass(self, x: np.ndarray, target_gd_ms: float, center_freq_hz: float = 2.5) -> np.ndarray:
        """Apply continuous slider-controlled unitary all-pass phase dispersion (for live web demo)."""
        if target_gd_ms <= 0.5:
            return np.asarray(x, dtype=np.float32)
        secs = design_target_group_delay_probe(
            target_peak_gd_ms=float(target_gd_ms),
            fs=self.fs,
            center_freq_hz=float(center_freq_hz),
        )
        return apply_allpass_sosfilt(x, secs, steady_state=True)

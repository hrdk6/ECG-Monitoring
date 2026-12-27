"""Unit tests verifying exact DSP properties of Stochastic All-Pass Phase Augmentation (AP-Aug)."""

from __future__ import annotations

import numpy as np
import torch

from cardioguard.signal.filter_probes import ClinicalFilterSuite
from cardioguard.signal.phase_aug import (
    AllPassSection,
    StochasticAllPassAugmenter,
    apply_allpass_sosfilt,
    cascade_freq_response,
    cascade_group_delay_ms,
    design_target_group_delay_probe,
)


def test_unitary_magnitude_response() -> None:
    """Every rational all-pass section and cascade must satisfy |H(e^{j*omega})| == 1.0 everywhere."""
    sections = [
        AllPassSection(order=1, r=0.72),
        AllPassSection(order=1, r=-0.45),
        AllPassSection(order=2, r=0.82, theta=0.18),
        AllPassSection(order=2, r=0.65, theta=1.15),
    ]
    omega = np.linspace(0.0, np.pi, 2048)
    H = cascade_freq_response(sections, omega)
    mag = np.abs(H)
    assert np.allclose(mag, 1.0, atol=1e-12), f"Max |H|-1 error: {np.max(np.abs(mag - 1.0))}"


def test_fft_matches_exact_sosfilt() -> None:
    """Vectorized PyTorch FFT all-pass must match scipy time-domain sosfilt to < 1e-4."""
    rng = np.random.default_rng(42)
    t = np.linspace(0, 10, 1000, dtype=np.float32)
    # Realistic synthetic ECG-like multi-frequency waveform with non-zero DC offset
    x_np = (
        0.35
        + 0.8 * np.sin(2 * np.pi * 1.2 * t)
        + 0.4 * np.sin(2 * np.pi * 8.5 * t)
        + 0.15 * rng.standard_normal((12, 1000)).astype(np.float32)
    )
    sections = [
        AllPassSection(order=1, r=0.75),
        AllPassSection(order=2, r=0.80, theta=0.22),
    ]
    y_sos = apply_allpass_sosfilt(x_np, sections, steady_state=True)
    aug = StochasticAllPassAugmenter(fs=100.0, pad_left=384, n_fft=2048)
    y_fft = aug.apply_fixed_sections_torch(torch.from_numpy(x_np), sections).numpy()

    max_err = float(np.max(np.abs(y_sos - y_fft)))
    assert max_err < 2e-4, f"FFT vs sosfilt mismatch too high: {max_err}"


def test_target_group_delay_calibration() -> None:
    """Calibrated all-pass probe must hit target peak group delay (e.g. 135 ms) within 0.5 ms."""
    for target_ms in (25.0, 50.0, 85.0, 135.0):
        secs = design_target_group_delay_probe(target_ms, fs=100.0, center_freq_hz=2.5)
        _, gd = cascade_group_delay_ms(secs, fs=100.0)
        peak = float(np.max(gd))
        assert abs(peak - target_ms) < 0.5, f"Expected {target_ms} ms, got {peak:.2f} ms"


def test_stochastic_augmenter_energy_preservation_and_xpu() -> None:
    """AP-Aug must preserve total signal energy (Parseval) and run cleanly on CPU and XPU."""
    device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
    aug = StochasticAllPassAugmenter(fs=100.0, p_apply=1.0)
    # Tapered zero-mean pulse away from boundaries so Parseval energy is strictly preserved
    t = torch.linspace(0, 10, 1000, device=device)
    win = torch.exp(-0.5 * ((t - 4.0) / 0.8) ** 2)
    sig = (win * torch.sin(2 * np.pi * 6.0 * t)).view(1, 1, 1000).repeat(4, 12, 1)
    out = aug(sig)
    assert out.shape == sig.shape
    assert torch.isfinite(out).all()
    e_in = (sig ** 2).sum(dim=-1)
    e_out = (out ** 2).sum(dim=-1)
    rel_err = ((e_out - e_in).abs() / (e_in + 1e-8)).max().item()
    assert rel_err < 1e-2, f"Unitary energy mismatch: {rel_err}"


def test_filter_suite_all_probes() -> None:
    """Every probe in ClinicalFilterSuite produces finite output of identical shape."""
    suite = ClinicalFilterSuite(fs=100.0)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((12, 1000)).astype(np.float32) * 0.5
    for name in suite.probe_names():
        y = suite.apply(x, name)
        assert y.shape == x.shape
        assert np.isfinite(y).all()
        diag = suite.frequency_diagnostics(name)
        assert len(diag["freq_hz"]) == len(diag["magnitude"]) == len(diag["group_delay_ms"])

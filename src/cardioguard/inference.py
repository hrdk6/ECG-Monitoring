"""Production clinical inference, real-time filter simulation, and Grad-CAM explainability engine."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from cardioguard.config import (
    CANONICAL_LEADS,
    CHECKPOINTS_DIR,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    CLASS_URGENCY,
    COHORT_INFO,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    SAMPLING_RATE,
)
from cardioguard.data.dataset import load_cohort_arrays, load_normalization_stats
from cardioguard.models.calibration import ClinicalCalibrator
from cardioguard.models.gradcam import compute_ecg_gradcam
from cardioguard.models.inception1d import SEInception1D
from cardioguard.models.xresnet1d import XResNet1DSE
from cardioguard.signal.filter_probes import ClinicalFilterSuite


class CardioGuardEngine:
    """Thread-safe clinical 12-lead ECG inference engine powering both CLI and FastAPI dashboard."""

    def __init__(
        self,
        checkpoints_dir: Path = CHECKPOINTS_DIR,
        processed_dir: Path = PROCESSED_DATA_DIR,
        metrics_dir: Path = METRICS_DIR,
    ) -> None:
        self.checkpoints_dir = checkpoints_dir
        self.processed_dir = processed_dir
        self.metrics_dir = metrics_dir
        # CPU inference for single 12x1000 ECG takes ~12 ms and avoids XPU context lock across HTTP threads
        self.device = torch.device("cpu")
        self.lead_mean, self.lead_std = load_normalization_stats(processed_dir)
        self.filter_suite = ClinicalFilterSuite(fs=float(SAMPLING_RATE))

        self.models: dict[str, nn.Module] = {
            "xresnet1d_baseline": self._load_model(checkpoints_dir / "xresnet1d_baseline.pt"),
            "xresnet1d_ap_aug": self._load_model(checkpoints_dir / "xresnet1d_ap_aug.pt"),
            "inception1d_ap_aug": self._load_model(checkpoints_dir / "inception1d_ap_aug.pt"),
        }
        self.calibrators: dict[str, ClinicalCalibrator] = {
            name: ClinicalCalibrator.load(checkpoints_dir / f"{name}_calibrator.json")
            for name in ("xresnet1d_baseline", "xresnet1d_ap_aug", "inception1d_ap_aug", "ensemble_ap_aug")
        }

        # Lazy cache for real patient cohorts browsable in the clinical web UI
        self._cohort_cache: dict[str, tuple[np.ndarray, np.ndarray, pd.DataFrame]] = {}
        self.available_cohorts: list[str] = [
            c
            for c in ("ptbxl_test", "cpsc2018", "cpsc2018_plus_extra", "georgia", "chapman_shaoxing")
            if (processed_dir / f"{c}_X.npy").exists()
        ]
        self._benchmark_cache: dict[str, Any] | None = None

    def _load_model(self, path: Path) -> nn.Module:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        arch = ckpt["arch"]
        kwargs = ckpt.get("model_kwargs")
        if arch == "xresnet1d_se":
            model: nn.Module = XResNet1DSE(**(kwargs or {"base_channels": 48, "blocks_per_stage": (2, 2, 2, 2), "dropout": 0.25}))
        else:
            model = SEInception1D(**(kwargs or {"nb_filters": 32, "bottleneck_ch": 32, "kernel_sizes": (5, 11, 21, 41), "dropout": 0.25}))
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model.to(self.device)

    def _get_cohort(self, cohort: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        if cohort not in self._cohort_cache:
            if cohort not in self.available_cohorts:
                raise KeyError(f"Unknown or unavailable cohort: {cohort}")
            self._cohort_cache[cohort] = load_cohort_arrays(cohort, self.processed_dir)
        return self._cohort_cache[cohort]

    def get_benchmark_results(self) -> dict[str, Any]:
        if self._benchmark_cache is None:
            p = self.metrics_dir / "full_benchmark.json"
            if p.exists():
                self._benchmark_cache = json.loads(p.read_text(encoding="utf-8"))
            else:
                self._benchmark_cache = {}
        return self._benchmark_cache

    def list_curated_cases(self, cohort: str, pathology_filter: str = "ALL", limit: int = 24) -> list[dict[str, Any]]:
        """Return real hospital patients from Germany/China/USA for interactive clinical screening."""
        _, Y, meta = self._get_cohort(cohort)
        indices = np.arange(len(Y))
        if pathology_filter != "ALL" and pathology_filter in CLASS_NAMES:
            cls_idx = CLASS_NAMES.index(pathology_filter)
            indices = indices[Y[:, cls_idx] > 0.5]

        # Deterministic evenly spaced slice across cohort for diversity
        if len(indices) > limit:
            step = max(1, len(indices) // limit)
            indices = indices[::step][:limit]

        cases: list[dict[str, Any]] = []
        for idx in indices:
            i = int(idx)
            row = meta.iloc[i]
            labels = [CLASS_NAMES[k] for k in range(len(CLASS_NAMES)) if Y[i, k] > 0.5]
            age_val = row.get("age", np.nan)
            cases.append(
                {
                    "cohort": cohort,
                    "index": i,
                    "record_id": str(row.get("ecg_id", row.get("record_id", f"{cohort}_{i}"))),
                    "age": None if pd.isna(age_val) else int(round(float(age_val))),
                    "sex": str(row.get("sex_label", "Unknown")),
                    "device": str(row.get("device", COHORT_INFO.get(cohort, {}).get("institution", cohort))),
                    "ground_truth": labels if labels else ["OTHER"],
                }
            )
        return cases

    def screen_signal(
        self,
        ecg_mv: np.ndarray,
        filter_probe: str = "clean",
        custom_gd_ms: float | None = None,
        explain_class: str | None = None,
        ground_truth: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run full clinical screening + Baseline vs AP-Aug comparison + 12-Lead Grad-CAM."""
        x_clean = np.asarray(ecg_mv, dtype=np.float32)
        if custom_gd_ms is not None and custom_gd_ms > 0.5:
            x_filt = self.filter_suite.apply_custom_allpass(x_clean, target_gd_ms=float(custom_gd_ms))
            probe_label = f"Custom All-Pass ({custom_gd_ms:.0f} ms group delay)"
        else:
            x_filt = self.filter_suite.apply(x_clean, filter_probe)
            probe_label = self.filter_suite.specs[filter_probe].display_name

        # Standardize with PTB-XL train global stats
        mean = self.lead_mean.reshape(12, 1)
        std = np.maximum(self.lead_std.reshape(12, 1), 1e-4)
        x_norm = ((x_filt - mean) / std).astype(np.float32)
        x_tensor = torch.from_numpy(x_norm[None, ...]).to(self.device)

        with torch.no_grad():
            z_base = self.models["xresnet1d_baseline"](x_tensor).cpu().numpy()[0]
            z_ap = self.models["xresnet1d_ap_aug"](x_tensor).cpu().numpy()[0]
            z_inc = self.models["inception1d_ap_aug"](x_tensor).cpu().numpy()[0]
            z_ens = 0.55 * z_ap + 0.45 * z_inc

        p_base = self.calibrators["xresnet1d_baseline"].calibrate_probs(z_base)
        p_ap = self.calibrators["xresnet1d_ap_aug"].calibrate_probs(z_ap)
        p_ens = self.calibrators["ensemble_ap_aug"].calibrate_probs(z_ens)

        triage_ens = self.calibrators["ensemble_ap_aug"].triage_assessment(p_ens)
        triage_base = self.calibrators["xresnet1d_baseline"].triage_assessment(p_base)

        # Pick highest-probability pathology (or requested class) for Grad-CAM explanation
        if explain_class and explain_class in CLASS_NAMES:
            cam_cls = explain_class
        else:
            # Prefer highest pathology if any > 0.25, otherwise NORM
            path_probs = p_ens[1:]  # MI, STTC, CD, HYP, AFIB
            if float(np.max(path_probs)) >= 0.22:
                cam_cls = CLASS_NAMES[1 + int(np.argmax(path_probs))]
            else:
                cam_cls = "NORM"

        cam_idx = CLASS_NAMES.index(cam_cls)
        cam_ap = compute_ecg_gradcam(self.models["xresnet1d_ap_aug"], x_tensor, cam_idx)

        # Estimate heart rate from Lead II / V5 composite QRS envelope
        est_hr = _estimate_heart_rate_bpm(x_filt, fs=SAMPLING_RATE)

        return {
            "metadata": metadata or {},
            "ground_truth": ground_truth,
            "filter_applied": {
                "probe": filter_probe,
                "custom_gd_ms": custom_gd_ms,
                "label": probe_label,
            },
            "estimated_hr_bpm": est_hr,
            "triage": triage_ens,
            "baseline_triage": triage_base,
            "model_comparison": {
                "classes": list(CLASS_NAMES),
                "descriptions": CLASS_DESCRIPTIONS,
                "urgency": CLASS_URGENCY,
                "ensemble_ap_aug": [round(float(v), 4) for v in p_ens],
                "xresnet1d_ap_aug": [round(float(v), 4) for v in p_ap],
                "xresnet1d_baseline": [round(float(v), 4) for v in p_base],
                "screening_thresholds": [
                    self.calibrators["ensemble_ap_aug"].high_sens_thresholds[c] for c in CLASS_NAMES
                ],
                "f1_thresholds": [
                    self.calibrators["ensemble_ap_aug"].f1_thresholds[c] for c in CLASS_NAMES
                ],
            },
            "explainability": {
                "explained_class": cam_cls,
                "explained_class_name": CLASS_DESCRIPTIONS[cam_cls],
                "temporal_cam": [round(float(v), 3) for v in cam_ap["temporal_cam"]],
                "lead_importance": {
                    lead: round(float(cam_ap["lead_importance"][i]), 4)
                    for i, lead in enumerate(CANONICAL_LEADS)
                },
            },
            "leads": list(CANONICAL_LEADS),
            "sampling_rate": SAMPLING_RATE,
            "signal_clean_mv": np.round(x_clean, 3).tolist(),
            "signal_filtered_mv": np.round(x_filt, 3).tolist(),
        }

    def screen_cohort_record(
        self,
        cohort: str,
        index: int,
        filter_probe: str = "clean",
        custom_gd_ms: float | None = None,
        explain_class: str | None = None,
    ) -> dict[str, Any]:
        X, Y, meta = self._get_cohort(cohort)
        if index < 0 or index >= len(Y):
            raise IndexError(f"Record index {index} out of bounds for {cohort} (N={len(Y)})")
        row = meta.iloc[index]
        gt = [CLASS_NAMES[k] for k in range(len(CLASS_NAMES)) if Y[index, k] > 0.5]
        age_val = row.get("age", np.nan)
        info = COHORT_INFO.get(cohort, {})
        md = {
            "cohort": cohort,
            "cohort_name": info.get("name", cohort),
            "country": info.get("country", "Unknown"),
            "institution": info.get("institution", "Clinical Center"),
            "record_id": str(row.get("ecg_id", row.get("record_id", f"{cohort}_{index}"))),
            "age": None if pd.isna(age_val) else int(round(float(age_val))),
            "sex": str(row.get("sex_label", "Unknown")),
            "device": str(row.get("device", "Hospital 12-Lead ECG Machine")),
        }
        return self.screen_signal(
            ecg_mv=np.asarray(X[index], dtype=np.float32),
            filter_probe=filter_probe,
            custom_gd_ms=custom_gd_ms,
            explain_class=explain_class,
            ground_truth=gt if gt else ["OTHER"],
            metadata=md,
        )


def _estimate_heart_rate_bpm(x_mv: np.ndarray, fs: int = SAMPLING_RATE) -> int | None:
    from scipy import signal as sp_signal

    qrs_leads = x_mv[[1, 6, 10]]  # II, V1, V5
    diff_sq = np.mean(np.diff(qrs_leads, axis=-1) ** 2, axis=0)
    k = np.ones(max(1, int(0.08 * fs)), dtype=np.float32) / max(1, int(0.08 * fs))
    env = np.convolve(diff_sq, k, mode="same")
    thr = float(np.percentile(env, 75)) + 0.25 * float(np.max(env) - np.percentile(env, 75))
    peaks, _ = sp_signal.find_peaks(env, distance=int(0.28 * fs), height=max(thr, 1e-5))
    if len(peaks) < 2:
        return None
    rr_med = float(np.median(np.diff(peaks))) / fs
    if rr_med <= 0.15 or rr_med > 2.5:
        return None
    return int(round(60.0 / rr_med))

"""Post-hoc clinical probability calibration, threshold optimization, and triage stratification.

All parameters (per-class temperatures and clinical operating thresholds) are fit STRICTLY
on the German validation fold (PTB-XL Fold 9) — never touching Fold 10 or any external cohort!
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
import json
from typing import Any

import numpy as np

from cardioguard.config import CLASS_DESCRIPTIONS, CLASS_NAMES, CLASS_URGENCY


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _binary_nll(temp: float, logits: np.ndarray, targets: np.ndarray) -> float:
    probs = sigmoid(logits / max(temp, 1e-3))
    eps = 1e-7
    p = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p)))


@dataclass
class ClinicalCalibrator:
    """Per-class temperature scaling + Val-tuned clinical screening operating points."""

    temperatures: dict[str, float]
    f1_thresholds: dict[str, float]
    high_sens_thresholds: dict[str, float]  # >=90% sensitivity screening thresholds for MI & AFIB
    target_sensitivities: dict[str, float]

    @classmethod
    def fit(
        cls,
        val_logits: np.ndarray,
        val_targets: np.ndarray,
        target_sensitivities: dict[str, float] | None = None,
    ) -> "ClinicalCalibrator":
        """Fit temperature scaling and clinical thresholds strictly on PTB-XL Validation Fold 9."""
        from scipy.optimize import minimize_scalar
        from sklearn.metrics import f1_score, roc_curve
        if target_sensitivities is None:
            target_sensitivities = {
                "NORM": 0.85,
                "MI": 0.90,     # High sensitivity so rural clinics do not miss heart attacks
                "STTC": 0.88,
                "CD": 0.88,
                "HYP": 0.85,
                "AFIB": 0.92,   # High sensitivity for atrial fibrillation screening
            }

        temps: dict[str, float] = {}
        f1_thrs: dict[str, float] = {}
        hs_thrs: dict[str, float] = {}

        for i, name in enumerate(CLASS_NAMES):
            z = val_logits[:, i].astype(np.float64)
            y = val_targets[:, i].astype(np.float64)

            res = minimize_scalar(_binary_nll, bounds=(0.25, 5.0), args=(z, y), method="bounded")
            t_opt = float(res.x)
            temps[name] = round(t_opt, 4)

            p = sigmoid(z / t_opt)
            # 1) F1-optimal threshold
            best_f1, best_t = -1.0, 0.5
            for thr in np.linspace(0.05, 0.95, 91):
                score = f1_score(y, (p >= thr).astype(int), zero_division=0)
                if score > best_f1:
                    best_f1, best_t = float(score), float(thr)
            f1_thrs[name] = round(best_t, 4)

            # 2) High-sensitivity clinical screening threshold
            fpr, tpr, thresholds = roc_curve(y, p)
            target_s = target_sensitivities.get(name, 0.88)
            valid = np.where(tpr >= target_s)[0]
            if len(valid) > 0:
                # Choose highest threshold (best specificity) that still achieves >= target sensitivity
                idx = int(valid[0])
                hs_t = float(np.clip(thresholds[idx], 0.03, 0.95))
            else:
                hs_t = 0.25
            hs_thrs[name] = round(hs_t, 4)

        return cls(
            temperatures=temps,
            f1_thresholds=f1_thrs,
            high_sens_thresholds=hs_thrs,
            target_sensitivities=target_sensitivities,
        )

    def calibrate_probs(self, logits: np.ndarray) -> np.ndarray:
        """Convert raw logits (..., 6) to calibrated probabilities using per-class temperatures."""
        temps = np.array([self.temperatures[c] for c in CLASS_NAMES], dtype=np.float32)
        return sigmoid(np.asarray(logits, dtype=np.float32) / temps).astype(np.float32)

    def triage_assessment(self, probs_1d: np.ndarray, mode: str = "screening") -> dict[str, Any]:
        """Generate structured clinical triage decision for ambulance / rural clinic deployment.

        Tiers:
          - STAT (RED): High-probability MI or AFIB (immediate emergency physician / cath-lab alert)
          - URGENT (AMBER): Detected STTC, CD, HYP, or borderline MI/AFIB requiring urgent review
          - ROUTINE (GREEN): High NORM likelihood with no active clinical alerts
        """
        probs = {c: float(probs_1d[i]) for i, c in enumerate(CLASS_NAMES)}
        thrs = self.high_sens_thresholds if mode == "screening" else self.f1_thresholds

        alerts: list[dict[str, Any]] = []
        for c in ("MI", "AFIB", "STTC", "CD", "HYP"):
            p = probs[c]
            thr_screen = self.high_sens_thresholds[c]
            thr_f1 = self.f1_thresholds[c]
            if p >= thr_screen:
                confidence_band = "HIGH" if p >= max(thr_f1, 0.55) else "MODERATE"
                alerts.append(
                    {
                        "code": c,
                        "name": CLASS_DESCRIPTIONS[c],
                        "probability": round(p, 4),
                        "threshold": round(thrs[c], 4),
                        "urgency": CLASS_URGENCY[c],
                        "confidence": confidence_band,
                    }
                )

        # Determine overall clinical triage level
        mi_stat = probs["MI"] >= self.f1_thresholds["MI"] or probs["MI"] >= 0.45
        afib_stat = probs["AFIB"] >= self.f1_thresholds["AFIB"] or probs["AFIB"] >= 0.50
        severe_sttc = probs["STTC"] >= max(0.75, self.f1_thresholds["STTC"] + 0.2)

        if mi_stat or afib_stat or severe_sttc:
            tier = "STAT"
            color = "red"
            action = (
                "IMMEDIATE EMERGENCY ESCALATION: High-priority cardiac pattern detected. "
                "Alert on-call physician / EMS cath-lab protocol immediately and repeat 12-lead ECG."
            )
        elif alerts or probs["NORM"] < self.f1_thresholds["NORM"]:
            tier = "URGENT"
            color = "amber"
            action = (
                "PRIORITY PHYSICIAN REVIEW: Non-normal waveform or conduction/repolarization "
                "abnormality flagged. Route to clinician queue ahead of routine ECGs."
            )
        else:
            tier = "ROUTINE"
            color = "green"
            action = (
                "ROUTINE SCREENING: No high-risk acute MI, arrhythmia, or conduction defect "
                "patterns flagged. Standard clinician sign-off applies."
            )

        # Predictive uncertainty (mean normalized binary entropy across pathologies)
        p_path = np.clip([probs[c] for c in ("MI", "STTC", "CD", "HYP", "AFIB")], 1e-6, 1 - 1e-6)
        entropy = float(np.mean(-(p_path * np.log2(p_path) + (1 - p_path) * np.log2(1 - p_path))))

        return {
            "tier": tier,
            "color": color,
            "action": action,
            "uncertainty_bits": round(entropy, 4),
            "probabilities": {k: round(v, 4) for k, v in probs.items()},
            "alerts": sorted(alerts, key=lambda a: a["probability"], reverse=True),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ClinicalCalibrator":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(**data)

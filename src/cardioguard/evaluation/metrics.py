"""Statistical evaluation metrics, calibration, paired bootstrap significance, and recovery %."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

from cardioguard.config import CLASS_NAMES, PTBXL_SUPERCLASSES


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    """Compute binary Expected Calibration Error (ECE) using equal-width probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def reliability_curve_data(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> dict[str, list[float]]:
    """Compute bin-wise mean confidence, empirical accuracy, and counts for reliability diagrams."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            confs.append(float(y_prob[mask].mean()))
            accs.append(float(y_true[mask].mean()))
            counts.append(cnt)
    return {"confidence": confs, "accuracy": accs, "counts": counts}


def _safe_auroc(y: np.ndarray, p: np.ndarray) -> float | None:
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, p))


def compute_multilabel_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eval_classes: Sequence[str] | None = None,
    f1_thresholds: dict[str, float] | None = None,
    high_sens_thresholds: dict[str, float] | None = None,
    min_positives: int = 10,
) -> dict[str, Any]:
    """Compute comprehensive clinical screening metrics across all evaluable classes."""
    y_true = np.asarray(y_true, dtype=np.float32)
    y_prob = np.asarray(y_prob, dtype=np.float32)
    allowed = set(eval_classes) if eval_classes is not None else set(CLASS_NAMES)

    per_class: dict[str, dict[str, Any]] = {}
    aurocs_all: list[float] = []
    auprcs_all: list[float] = []
    aurocs_super5: list[float] = []
    eces: list[float] = []
    briers: list[float] = []

    for i, cls in enumerate(CLASS_NAMES):
        yt = y_true[:, i]
        yp = y_prob[:, i]
        n_pos = int(yt.sum())
        n_neg = int(len(yt) - n_pos)
        if cls not in allowed or n_pos < min_positives or n_neg < min_positives:
            per_class[cls] = {
                "evaluable": False,
                "n_pos": n_pos,
                "prevalence": round(n_pos / max(len(yt), 1), 5),
            }
            continue

        auroc = float(roc_auc_score(yt, yp))
        auprc = float(average_precision_score(yt, yp))
        ece = expected_calibration_error(yt, yp)
        brier = float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0)))

        thr_f1 = f1_thresholds.get(cls, 0.5) if f1_thresholds else 0.5
        pred_f1 = (yp >= thr_f1).astype(int)
        f1 = float(f1_score(yt, pred_f1, zero_division=0))

        thr_hs = high_sens_thresholds.get(cls, thr_f1) if high_sens_thresholds else thr_f1
        pred_hs = (yp >= thr_hs).astype(int)
        tp = int(((pred_hs == 1) & (yt == 1)).sum())
        fn = int(((pred_hs == 0) & (yt == 1)).sum())
        tn = int(((pred_hs == 0) & (yt == 0)).sum())
        fp = int(((pred_hs == 1) & (yt == 0)).sum())
        sens_hs = tp / max(tp + fn, 1)
        spec_hs = tn / max(tn + fp, 1)

        per_class[cls] = {
            "evaluable": True,
            "n_pos": n_pos,
            "prevalence": round(n_pos / max(len(yt), 1), 5),
            "auroc": round(auroc, 5),
            "auprc": round(auprc, 5),
            "f1": round(f1, 5),
            "sensitivity_at_screen_thr": round(sens_hs, 5),
            "specificity_at_screen_thr": round(spec_hs, 5),
            "ece": round(ece, 5),
            "brier": round(brier, 5),
        }
        aurocs_all.append(auroc)
        auprcs_all.append(auprc)
        eces.append(ece)
        briers.append(brier)
        if cls in PTBXL_SUPERCLASSES:
            aurocs_super5.append(auroc)

    return {
        "n_samples": int(len(y_true)),
        "evaluable_classes": [c for c in CLASS_NAMES if per_class[c].get("evaluable", False)],
        "macro_auroc": round(float(np.mean(aurocs_all)), 5) if aurocs_all else None,
        "macro_auroc_super5": round(float(np.mean(aurocs_super5)), 5) if aurocs_super5 else None,
        "macro_auprc": round(float(np.mean(auprcs_all)), 5) if auprcs_all else None,
        "macro_ece": round(float(np.mean(eces)), 5) if eces else None,
        "macro_brier": round(float(np.mean(briers)), 5) if briers else None,
        "per_class": per_class,
    }


def bootstrap_macro_auroc_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    eval_classes: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute 1000x bootstrap 95% confidence interval for macro-AUROC."""
    rng = np.random.default_rng(seed)
    idx_list = [CLASS_NAMES.index(c) for c in eval_classes]
    yt = np.asarray(y_true[:, idx_list], dtype=np.float32)
    yp = np.asarray(y_prob[:, idx_list], dtype=np.float32)
    n = len(yt)
    scores: list[float] = []
    for _ in range(n_boot):
        samp = rng.integers(0, n, size=n)
        cls_aucs = []
        for j in range(len(idx_list)):
            a = _safe_auroc(yt[samp, j], yp[samp, j])
            if a is not None:
                cls_aucs.append(a)
        if len(cls_aucs) == len(idx_list):
            scores.append(float(np.mean(cls_aucs)))
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 5),
        "ci_low": round(float(np.percentile(arr, 2.5)), 5),
        "ci_high": round(float(np.percentile(arr, 97.5)), 5),
        "std": round(float(arr.std()), 5),
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    prob_baseline: np.ndarray,
    prob_improved: np.ndarray,
    eval_classes: Sequence[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap hypothesis test comparing `prob_improved - prob_baseline` macro-AUROC."""
    rng = np.random.default_rng(seed)
    idx_list = [CLASS_NAMES.index(c) for c in eval_classes]
    yt = np.asarray(y_true[:, idx_list], dtype=np.float32)
    pa = np.asarray(prob_baseline[:, idx_list], dtype=np.float32)
    pb = np.asarray(prob_improved[:, idx_list], dtype=np.float32)
    n = len(yt)

    # Point estimate
    obs_a = float(np.mean([roc_auc_score(yt[:, j], pa[:, j]) for j in range(len(idx_list))]))
    obs_b = float(np.mean([roc_auc_score(yt[:, j], pb[:, j]) for j in range(len(idx_list))]))
    obs_delta = obs_b - obs_a

    deltas: list[float] = []
    for _ in range(n_boot):
        samp = rng.integers(0, n, size=n)
        aucs_a, aucs_b = [], []
        ok = True
        for j in range(len(idx_list)):
            aa = _safe_auroc(yt[samp, j], pa[samp, j])
            ab = _safe_auroc(yt[samp, j], pb[samp, j])
            if aa is None or ab is None:
                ok = False
                break
            aucs_a.append(aa)
            aucs_b.append(ab)
        if ok:
            deltas.append(float(np.mean(aucs_b) - np.mean(aucs_a)))

    arr = np.asarray(deltas, dtype=np.float64)
    # Two-sided p-value for H0: delta == 0
    p_le = float(np.mean(arr <= 0.0))
    p_ge = float(np.mean(arr >= 0.0))
    p_val = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "auroc_baseline": round(obs_a, 5),
        "auroc_improved": round(obs_b, 5),
        "delta": round(obs_delta, 5),
        "ci_low": round(float(np.percentile(arr, 2.5)), 5),
        "ci_high": round(float(np.percentile(arr, 97.5)), 5),
        "p_value": round(max(p_val, 1.0 / (n_boot + 1)), 6),
    }


def compute_phase_recovery_pct(
    base_clean: float,
    base_probe: float,
    ap_clean: float,
    ap_probe: float,
) -> dict[str, float | None]:
    """Compute phase-induced AUROC drop and % recovery (Garcia-Casas Oct 2026 definition)."""
    drop_base = base_clean - base_probe
    drop_ap = ap_clean - ap_probe
    abs_gain_on_probe = ap_probe - base_probe
    if drop_base <= 1e-5:
        rec_pct = None
    else:
        rec_pct = round(100.0 * (drop_base - drop_ap) / drop_base, 2)
    return {
        "baseline_drop": round(drop_base, 5),
        "ap_aug_drop": round(drop_ap, 5),
        "probe_auroc_gain": round(abs_gain_on_probe, 5),
        "recovery_pct": rec_pct,
    }

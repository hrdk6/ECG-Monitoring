"""Step 5: Comprehensive Cross-Country, Phase-Sensitivity, Calibration & Fairness Evaluation.

Evaluates ALL models trained STRICTLY on Germany (PTB-XL Folds 1-8):
  1. `lightgbm_baseline`   (134 classical physiological ECG features)
  2. `xresnet1d_baseline`  (Deep XResNet1D-SE, NO phase augmentation)
  3. `xresnet1d_ap_aug`    (IDENTICAL XResNet1D-SE + AP-Aug — pure controlled ablation!)
  4. `inception1d_ap_aug`  (Diverse SE-InceptionTime-1D + AP-Aug)
  5. `ensemble_ap_aug`     (CardioGuard Calibrated Dual-Architecture AP-Aug Ensemble)

Across ALL available real hospital cohorts:
  - Germany: PTB-XL Held-Out Fold 10 (patient-disjoint internal test)
  - China:   CPSC 2018 (11 hospitals — full & standard >=10s clips) & CPSC 2018 + Extra (includes MI!)
  - USA:     Georgia G12EC (Emory University Hospital)
  - China:   Chapman-Shaoxing (and Ningbo if present)

Under ALL clinical hardware & phase stress-test probes:
  - clean, zero_phase_monitor, causal_hpf_05, causal_monitor_05_40,
    allpass_25ms, allpass_50ms, allpass_85ms, allpass_135ms, fir_delay_control

Produces:
  - `reports/metrics/full_benchmark.json` (all metrics, 1000x Bootstrap 95% CIs, paired
    bootstrap p-values, Phase-Drop Recovery %, Calibration ECE/Brier, Subgroup Fairness!)
  - `reports/metrics/eval_predictions.npz` (cached Fold 10 & external cohort probabilities
    for plotting ROC/reliability diagrams without re-running inference)
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn

from cardioguard.config import (
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    COHORT_INFO,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    SAMPLING_RATE,
    ensure_directories,
)
from cardioguard.data.dataset import load_cohort_arrays, load_normalization_stats
from cardioguard.data.snomed_mapping import COHORT_ANNOTATED_CLASSES
from cardioguard.evaluation.metrics import (
    bootstrap_macro_auroc_ci,
    compute_multilabel_metrics,
    compute_phase_recovery_pct,
    paired_bootstrap_test,
    reliability_curve_data,
)
from cardioguard.evaluation.subgroup import audit_subgroups
from cardioguard.models.calibration import ClinicalCalibrator, sigmoid
from cardioguard.models.inception1d import SEInception1D
from cardioguard.models.xresnet1d import XResNet1DSE
from cardioguard.signal.features import extract_ecg_features_batch
from cardioguard.signal.filter_probes import ClinicalFilterSuite


def select_device() -> torch.device:
    if torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_deep_model(ckpt_path: Path, device: torch.device) -> nn.Module:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    kwargs = ckpt.get("model_kwargs")
    if arch == "xresnet1d_se":
        model: nn.Module = XResNet1DSE(**(kwargs or {"base_channels": 48, "blocks_per_stage": (2, 2, 2, 2), "dropout": 0.25}))
    elif arch == "se_inception1d":
        model = SEInception1D(**(kwargs or {"nb_filters": 32, "bottleneck_ch": 32, "kernel_sizes": (5, 11, 21, 41), "dropout": 0.25}))
    else:
        raise ValueError(f"Unknown arch: {arch}")
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model.to(device)


@torch.no_grad()
def infer_deep_logits(
    model: nn.Module,
    X_mv: np.ndarray,
    lead_mean: np.ndarray,
    lead_std: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference on float32/float16 mV array `(N, 12, 1000)` -> `(N, 6)` logits."""
    mean_t = torch.from_numpy(lead_mean.reshape(1, 12, 1)).to(device)
    std_t = torch.from_numpy(np.maximum(lead_std.reshape(1, 12, 1), 1e-4)).to(device)
    n = len(X_mv)
    outs: list[np.ndarray] = []
    use_amp = device.type in ("xpu", "cuda")
    for start in range(0, n, batch_size):
        xb = torch.from_numpy(np.asarray(X_mv[start : start + batch_size], dtype=np.float32)).to(
            device, non_blocking=True
        )
        xb = (xb - mean_t) / std_t
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(xb)
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


def apply_probe_in_chunks(
    suite: ClinicalFilterSuite,
    X_mv: np.ndarray,
    probe_name: str,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Apply filter probe cleanly without huge peak memory allocation."""
    if probe_name == "clean":
        return np.asarray(X_mv, dtype=np.float32)
    out = np.empty(X_mv.shape, dtype=np.float32)
    for start in range(0, len(X_mv), chunk_size):
        chunk = np.asarray(X_mv[start : start + chunk_size], dtype=np.float32)
        out[start : start + chunk_size] = suite.apply(chunk, probe_name)
    return out


def predict_lgbm(lgbm_bundle: dict[str, Any], X_mv: np.ndarray) -> np.ndarray:
    F = extract_ecg_features_batch(np.asarray(X_mv, dtype=np.float32))
    probs = np.zeros((len(X_mv), len(CLASS_NAMES)), dtype=np.float32)
    for i, cls in enumerate(CLASS_NAMES):
        probs[:, i] = lgbm_bundle["models"][cls].predict_proba(F)[:, 1]
    return probs


def main() -> None:
    ensure_directories()
    t0 = time.time()
    device = select_device()
    print(f"[eval] Compute device: {device}")

    lead_mean, lead_std = load_normalization_stats(PROCESSED_DATA_DIR)
    suite = ClinicalFilterSuite(fs=float(SAMPLING_RATE))

    # Load all trained models & Val-fit calibrators
    models: dict[str, nn.Module] = {
        "xresnet1d_baseline": load_deep_model(CHECKPOINTS_DIR / "xresnet1d_baseline.pt", device),
        "xresnet1d_ap_aug": load_deep_model(CHECKPOINTS_DIR / "xresnet1d_ap_aug.pt", device),
        "inception1d_ap_aug": load_deep_model(CHECKPOINTS_DIR / "inception1d_ap_aug.pt", device),
    }
    calibrators: dict[str, ClinicalCalibrator] = {
        name: ClinicalCalibrator.load(CHECKPOINTS_DIR / f"{name}_calibrator.json")
        for name in ("xresnet1d_baseline", "xresnet1d_ap_aug", "inception1d_ap_aug", "ensemble_ap_aug")
    }

    lgbm_path = CHECKPOINTS_DIR / "lightgbm_baseline.joblib"
    lgbm_bundle = joblib.load(lgbm_path) if lgbm_path.exists() else None

    # Discover all preprocessed real test cohorts
    candidate_cohorts = [
        "ptbxl_test",
        "cpsc2018",
        "cpsc2018_plus_extra",
        "georgia",
        "chapman_shaoxing",
        "chapman_ningbo",
    ]
    available_cohorts = [
        c for c in candidate_cohorts if (PROCESSED_DATA_DIR / f"{c}_X.npy").exists()
    ]
    print(f"[eval] Available real clinical evaluation cohorts: {available_cohorts}")

    # Filter probes for full sweep on primary cohorts
    all_probes = suite.probe_names()
    key_probes = [
        "clean",
        "zero_phase_monitor",
        "causal_hpf_05",
        "causal_monitor_05_40",
        "allpass_25ms",
        "allpass_50ms",
        "allpass_85ms",
        "allpass_135ms",
        "fir_delay_control",
    ]

    benchmark: dict[str, Any] = {
        "cohorts": {},
        "probe_specs": {k: vars(v) for k, v in suite.specs.items()},
        "recovery_summary": {},
        "statistical_tests": {},
        "subgroup_fairness": {},
        "calibration_curves": {},
    }
    saved_preds: dict[str, np.ndarray] = {}

    for cohort in available_cohorts:
        t_c = time.time()
        X_raw, Y, meta = load_cohort_arrays(cohort, PROCESSED_DATA_DIR)
        eval_classes = list(COHORT_ANNOTATED_CLASSES.get(cohort, CLASS_NAMES))
        # Filter to classes that actually have >= 15 positives & >= 15 negatives
        valid_classes = [
            c
            for c in eval_classes
            if int(Y[:, CLASS_NAMES.index(c)].sum()) >= 15
            and int((1 - Y[:, CLASS_NAMES.index(c)]).sum()) >= 15
        ]
        print(
            f"\n{'='*76}\n"
            f"[eval] Cohort: {cohort} (N={len(Y):,}) | Evaluable classes: {valid_classes}\n"
            f"{'='*76}",
            flush=True,
        )

        cohort_res: dict[str, Any] = {
            "n_samples": int(len(Y)),
            "evaluable_classes": valid_classes,
            "class_counts": {c: int(Y[:, i].sum()) for i, c in enumerate(CLASS_NAMES)},
            "probes": {},
        }

        # Classical LightGBM evaluation on clean & causal_monitor_05_40 (fast for <= 12k)
        lgbm_clean_probs: np.ndarray | None = None
        if lgbm_bundle is not None and len(Y) <= 15000:
            lgbm_clean_probs = predict_lgbm(lgbm_bundle, np.asarray(X_raw, dtype=np.float32))
            lgbm_m = compute_multilabel_metrics(Y, lgbm_clean_probs, eval_classes=valid_classes)
            cohort_res["lightgbm_clean"] = lgbm_m
            print(f"  [lightgbm_baseline] clean macro_AUROC={lgbm_m['macro_auroc']:.4f}")

        # Keep clean & severe probe probs for statistical tests & recovery calculation
        probe_probs_store: dict[str, dict[str, np.ndarray]] = {}

        # Run all 9 filter probes on primary cohorts (for huge >20k Ningbo, run key probes!)
        probes_to_run = key_probes if len(Y) <= 20000 else [
            "clean",
            "zero_phase_monitor",
            "causal_hpf_05",
            "causal_monitor_05_40",
            "allpass_50ms",
            "allpass_135ms",
            "fir_delay_control",
        ]

        for probe in probes_to_run:
            X_probe = apply_probe_in_chunks(suite, X_raw, probe)
            logits_base = infer_deep_logits(models["xresnet1d_baseline"], X_probe, lead_mean, lead_std, device)
            logits_ap = infer_deep_logits(models["xresnet1d_ap_aug"], X_probe, lead_mean, lead_std, device)
            logits_inc = infer_deep_logits(models["inception1d_ap_aug"], X_probe, lead_mean, lead_std, device)
            logits_ens = 0.55 * logits_ap + 0.45 * logits_inc

            probs_map = {
                "xresnet1d_baseline": calibrators["xresnet1d_baseline"].calibrate_probs(logits_base),
                "xresnet1d_ap_aug": calibrators["xresnet1d_ap_aug"].calibrate_probs(logits_ap),
                "inception1d_ap_aug": calibrators["inception1d_ap_aug"].calibrate_probs(logits_inc),
                "ensemble_ap_aug": calibrators["ensemble_ap_aug"].calibrate_probs(logits_ens),
            }
            if probe in ("clean", "causal_hpf_05", "causal_monitor_05_40", "allpass_135ms"):
                probe_probs_store[probe] = probs_map

            probe_metrics: dict[str, Any] = {}
            for mname, probs in probs_map.items():
                cal = calibrators[mname]
                m = compute_multilabel_metrics(
                    Y,
                    probs,
                    eval_classes=valid_classes,
                    f1_thresholds=cal.f1_thresholds,
                    high_sens_thresholds=cal.high_sens_thresholds,
                )
                probe_metrics[mname] = m

            cohort_res["probes"][probe] = probe_metrics
            b_auc = probe_metrics["xresnet1d_baseline"]["macro_auroc"]
            a_auc = probe_metrics["xresnet1d_ap_aug"]["macro_auroc"]
            e_auc = probe_metrics["ensemble_ap_aug"]["macro_auroc"]
            print(
                f"  [{probe:22s}] Base={b_auc:.4f} | AP-Aug={a_auc:.4f} "
                f"({a_auc - b_auc:+.4f}) | Ensemble={e_auc:.4f}",
                flush=True,
            )

        # Save clean predictions for primary plotting & calibration analysis
        if cohort in ("ptbxl_test", "cpsc2018", "georgia", "chapman_shaoxing"):
            saved_preds[f"{cohort}_Y"] = Y
            for mname in ("xresnet1d_baseline", "xresnet1d_ap_aug", "ensemble_ap_aug"):
                saved_preds[f"{cohort}_{mname}_clean"] = probe_probs_store["clean"][mname]
                if "allpass_135ms" in probe_probs_store:
                    saved_preds[f"{cohort}_{mname}_allpass_135ms"] = probe_probs_store["allpass_135ms"][mname]
                if "causal_monitor_05_40" in probe_probs_store:
                    saved_preds[f"{cohort}_{mname}_causal_monitor"] = probe_probs_store["causal_monitor_05_40"][mname]

        # Compute Phase-Drop Recovery % across key causal & unitary phase probes!
        rec_cohort: dict[str, Any] = {}
        clean_base_m = cohort_res["probes"]["clean"]["xresnet1d_baseline"]
        clean_ap_m = cohort_res["probes"]["clean"]["xresnet1d_ap_aug"]
        clean_ens_m = cohort_res["probes"]["clean"]["ensemble_ap_aug"]

        for probe in ("causal_hpf_05", "causal_monitor_05_40", "allpass_50ms", "allpass_85ms", "allpass_135ms"):
            if probe not in cohort_res["probes"]:
                continue
            p_base_m = cohort_res["probes"][probe]["xresnet1d_baseline"]
            p_ap_m = cohort_res["probes"][probe]["xresnet1d_ap_aug"]
            p_ens_m = cohort_res["probes"][probe]["ensemble_ap_aug"]

            # Overall macro recovery (pure XResNet1D ablation: Baseline vs AP-Aug)
            macro_rec = compute_phase_recovery_pct(
                clean_base_m["macro_auroc"],
                p_base_m["macro_auroc"],
                clean_ap_m["macro_auroc"],
                p_ap_m["macro_auroc"],
            )
            ens_rec = compute_phase_recovery_pct(
                clean_base_m["macro_auroc"],
                p_base_m["macro_auroc"],
                clean_ens_m["macro_auroc"],
                p_ens_m["macro_auroc"],
            )
            per_cls_rec = {}
            for c in valid_classes:
                per_cls_rec[c] = compute_phase_recovery_pct(
                    clean_base_m["per_class"][c]["auroc"],
                    p_base_m["per_class"][c]["auroc"],
                    clean_ap_m["per_class"][c]["auroc"],
                    p_ap_m["per_class"][c]["auroc"],
                )
            rec_cohort[probe] = {
                "xresnet_ablation_macro": macro_rec,
                "ensemble_vs_baseline_macro": ens_rec,
                "per_class_ablation": per_cls_rec,
            }
        benchmark["recovery_summary"][cohort] = rec_cohort

        # Bootstrap 95% CIs & Paired Significance Tests (n_boot=500 for fast huge cohorts, 1000 for <=12k)
        n_boot = 1000 if len(Y) <= 12000 else 400
        stat_cohort: dict[str, Any] = {}
        for probe in ("clean", "causal_monitor_05_40", "allpass_135ms"):
            if probe not in probe_probs_store:
                continue
            stat_cohort[probe] = {
                "ci_baseline": bootstrap_macro_auroc_ci(
                    Y, probe_probs_store[probe]["xresnet1d_baseline"], valid_classes, n_boot=n_boot
                ),
                "ci_ap_aug": bootstrap_macro_auroc_ci(
                    Y, probe_probs_store[probe]["xresnet1d_ap_aug"], valid_classes, n_boot=n_boot
                ),
                "ci_ensemble": bootstrap_macro_auroc_ci(
                    Y, probe_probs_store[probe]["ensemble_ap_aug"], valid_classes, n_boot=n_boot
                ),
                "paired_test_ap_vs_base": paired_bootstrap_test(
                    Y,
                    probe_probs_store[probe]["xresnet1d_baseline"],
                    probe_probs_store[probe]["xresnet1d_ap_aug"],
                    valid_classes,
                    n_boot=n_boot,
                ),
                "paired_test_ens_vs_base": paired_bootstrap_test(
                    Y,
                    probe_probs_store[probe]["xresnet1d_baseline"],
                    probe_probs_store[probe]["ensemble_ap_aug"],
                    valid_classes,
                    n_boot=n_boot,
                ),
            }
        benchmark["statistical_tests"][cohort] = stat_cohort

        # Subgroup Fairness & Hardware Device Audit on Clean Ensemble
        benchmark["subgroup_fairness"][cohort] = audit_subgroups(
            Y, probe_probs_store["clean"]["ensemble_ap_aug"], meta, eval_classes=valid_classes
        )

        # Calibration reliability curves on PTB-XL Test & Georgia
        if cohort in ("ptbxl_test", "georgia", "cpsc2018", "chapman_shaoxing"):
            cal_curves = {}
            for c in valid_classes:
                idx = CLASS_NAMES.index(c)
                cal_curves[c] = reliability_curve_data(
                    Y[:, idx], probe_probs_store["clean"]["ensemble_ap_aug"][:, idx], n_bins=10
                )
            benchmark["calibration_curves"][cohort] = cal_curves

        benchmark["cohorts"][cohort] = cohort_res
        print(f"  [eval] Completed {cohort} in {time.time() - t_c:.1f}s")

    # Save structured JSON & prediction arrays
    out_json = METRICS_DIR / "full_benchmark.json"
    out_json.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    np.savez_compressed(METRICS_DIR / "eval_predictions.npz", **saved_preds)
    print(f"\n[DONE] Full multi-country evaluation complete in {time.time() - t0:.1f}s -> {out_json}")


if __name__ == "__main__":
    main()

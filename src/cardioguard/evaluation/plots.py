"""Publication-grade clinical & scientific figures for CardioGuard AI.

Generates 7 high-resolution (300 DPI) figures directly from real experimental benchmarks:
  1. `fig1_cross_country_generalization.png` — Cold zero-shot transfer (Germany -> China -> USA)
  2. `fig2_phase_dispersion_stress_test.png` — Phase sensitivity sweep (0..135 ms) + FIR control + recovery %
  3. `fig3_pathology_phase_vulnerability.png` — Per-pathology drop & AP-Aug recovery heatmap
  4. `fig4_waveform_and_filter_physics.png` — Real German MI/CD ECG before & after causal/all-pass filtering + |H(f)| & tau_g(f)
  5. `fig5_roc_and_calibration.png` — 6-class ROC curves & Temperature-Scaled reliability diagrams
  6. `fig6_subgroup_fairness_audit.png` — Stratified AUROC by Age, Biological Sex, and ECG Hardware Device
  7. `fig7_gradcam_clinical_gallery.png` — Real 12-lead ECG Grad-CAM + anatomical lead attribution gallery
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from cardioguard.config import (
    CANONICAL_LEADS,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    FIGURES_DIR,
    SAMPLING_RATE,
)
from cardioguard.signal.filter_probes import ClinicalFilterSuite

# Cohesive clinical journal aesthetic
PALETTE = {
    "navy": "#0F2942",
    "crimson": "#D62828",
    "teal": "#0B8A72",
    "indigo": "#2563EB",
    "amber": "#D97706",
    "slate": "#475569",
    "light_grid": "#E2E8F0",
    "paper_bg": "#FFF8F8",
    "ecg_grid_minor": "#FDE2E2",
    "ecg_grid_major": "#F6BABA",
}

COHORT_LABELS = {
    "ptbxl_test": "Germany\n(PTB-XL Fold 10)",
    "cpsc2018": "China\n(CPSC 2018, 11 Hosp.)",
    "cpsc2018_plus_extra": "China\n(CPSC + Extra)",
    "georgia": "USA\n(Georgia G12EC)",
    "chapman_shaoxing": "China\n(Chapman-Shaoxing)",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_cross_country_generalization(benchmark: dict[str, Any], out_dir: Path = FIGURES_DIR) -> Path:
    """Fig 1: Cold cross-country zero-shot generalization (Clean vs Causal Ambulance Monitor)."""
    _configure_style()
    primary = [c for c in ("ptbxl_test", "cpsc2018", "georgia", "chapman_shaoxing") if c in benchmark["cohorts"]]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), sharey=True)

    panel_specs = [
        ("clean", "A. Native Hospital Signals (Zero-Shot Cross-Country Transfer)"),
        ("causal_monitor_05_40", "B. Real-Time Causal 0.5–40 Hz Ambulance Monitor Filter"),
    ]
    model_specs = [
        ("lightgbm_clean", "Classical LightGBM (134 Feats)", PALETTE["slate"]),
        ("xresnet1d_baseline", "XResNet1D-SE (Baseline)", PALETTE["crimson"]),
        ("xresnet1d_ap_aug", "XResNet1D-SE + AP-Aug", PALETTE["teal"]),
        ("ensemble_ap_aug", "CardioGuard AP-Aug Ensemble", PALETTE["indigo"]),
    ]

    for ax, (probe, title) in zip(axes, panel_specs):
        models_here = model_specs if probe == "clean" else model_specs[1:]
        n_m = len(models_here)
        x = np.arange(len(primary))
        width = 0.72 / n_m

        for j, (mkey, label, color) in enumerate(models_here):
            vals = []
            err_lo, err_hi = [], []
            for cohort in primary:
                cd = benchmark["cohorts"][cohort]
                if mkey == "lightgbm_clean":
                    v = cd.get("lightgbm_clean", {}).get("macro_auroc", np.nan)
                    vals.append(v)
                    err_lo.append(0.0)
                    err_hi.append(0.0)
                else:
                    v = cd["probes"][probe][mkey]["macro_auroc"]
                    vals.append(v)
                    ci_map = benchmark.get("statistical_tests", {}).get(cohort, {}).get(probe, {})
                    ci_key = {
                        "xresnet1d_baseline": "ci_baseline",
                        "xresnet1d_ap_aug": "ci_ap_aug",
                        "ensemble_ap_aug": "ci_ensemble",
                    }[mkey]
                    if ci_key in ci_map:
                        err_lo.append(max(0.0, v - ci_map[ci_key]["ci_low"]))
                        err_hi.append(max(0.0, ci_map[ci_key]["ci_high"] - v))
                    else:
                        err_lo.append(0.0)
                        err_hi.append(0.0)

            offset = (j - (n_m - 1) / 2.0) * width
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=label,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                yerr=[err_lo, err_hi] if any(e > 0 for e in err_hi) else None,
                capsize=2.5,
                error_kw={"elinewidth": 1.0, "ecolor": "#1E293B"},
                zorder=3,
            )
            for bar, v, ehi in zip(bars, vals, err_hi):
                if np.isfinite(v):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        v + ehi + 0.005,
                        f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=6.8,
                        fontweight="bold",
                        color="#0F172A",
                    )

        ax.set_title(title, pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([COHORT_LABELS.get(c, c) for c in primary], fontsize=9.5)
        ax.set_ylim(0.65, 1.02)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower left", fontsize=8.5)

    axes[0].set_ylabel("Macro-AUROC (95% Bootstrap CI)", fontweight="bold")
    fig.suptitle(
        "Trained Strictly on Germany (PTB-XL) — Tested Cold Across China & USA Hospitals",
        fontsize=14,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "fig1_cross_country_generalization.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_phase_dispersion_stress_test(benchmark: dict[str, Any], out_dir: Path = FIGURES_DIR) -> Path:
    """Fig 2: Unitary All-Pass phase dispersion sweep (0..135 ms) + FIR linear-phase control."""
    _configure_style()
    primary = [c for c in ("ptbxl_test", "cpsc2018", "georgia", "chapman_shaoxing") if c in benchmark["cohorts"]]
    n_c = len(primary)
    ncols = 2
    nrows = (n_c + 1) // 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 4.7 * nrows), sharey=True)
    axes_flat = np.atleast_1d(axes).ravel()

    ap_probes = [
        ("clean", 0.0),
        ("allpass_25ms", 25.0),
        ("allpass_50ms", 50.0),
        ("allpass_85ms", 85.0),
        ("allpass_135ms", 135.0),
    ]

    for ax, cohort in zip(axes_flat, primary):
        cd = benchmark["cohorts"][cohort]["probes"]
        gds = [gd for p, gd in ap_probes if p in cd]
        y_base = [cd[p]["xresnet1d_baseline"]["macro_auroc"] for p, _ in ap_probes if p in cd]
        y_ap = [cd[p]["xresnet1d_ap_aug"]["macro_auroc"] for p, _ in ap_probes if p in cd]
        y_ens = [cd[p]["ensemble_ap_aug"]["macro_auroc"] for p, _ in ap_probes if p in cd]

        ax.plot(gds, y_base, "-o", color=PALETTE["crimson"], lw=2.4, ms=6.5, label="XResNet1D Baseline (No AP-Aug)")
        ax.plot(gds, y_ap, "-s", color=PALETTE["teal"], lw=2.4, ms=6.5, label="XResNet1D + AP-Aug (Controlled)")
        ax.plot(gds, y_ens, "^--", color=PALETTE["indigo"], lw=2.2, ms=6.5, label="CardioGuard AP-Aug Ensemble")
        ax.fill_between(gds, y_base, y_ap, color=PALETTE["teal"], alpha=0.12)

        # FIR linear-phase constant delay control at 135 ms (proves delay alone does NOT cause collapse!)
        if "fir_delay_control" in cd:
            fir_base = cd["fir_delay_control"]["xresnet1d_baseline"]["macro_auroc"]
            ax.scatter(
                [135.0],
                [fir_base],
                marker="D",
                s=85,
                color=PALETTE["amber"],
                edgecolor="#1E293B",
                zorder=6,
                label="Baseline + Linear Delay Control (135 ms)",
            )

        # Annotate exact Phase-Drop Recovery % at 135 ms
        rec = (
            benchmark.get("recovery_summary", {})
            .get(cohort, {})
            .get("allpass_135ms", {})
            .get("xresnet_ablation_macro", {})
        )
        rec_pct = rec.get("recovery_pct")
        drop_b = rec.get("baseline_drop")
        drop_a = rec.get("ap_aug_drop")
        if rec_pct is not None:
            txt = (
                f"At 135 ms Dispersion (|H(f)|=1):\n"
                f"Baseline drop: {drop_b:+.3f}\n"
                f"AP-Aug drop:   {drop_a:+.3f}\n"
                f"Recovery: {rec_pct:.1f}%"
            )
            ax.text(
                0.03,
                0.06,
                txt,
                transform=ax.transAxes,
                fontsize=8.7,
                family="monospace",
                bbox={"boxstyle": "round,pad=0.45", "facecolor": "#F8FAFC", "edgecolor": PALETTE["teal"], "lw": 1.2},
            )

        ax.set_title(COHORT_LABELS.get(cohort, cohort).replace("\n", " — "), pad=8)
        ax.set_xlabel("Unitary All-Pass Peak Group Delay $\\tau_g$ (ms)  [|H(f)| = 1.0]")
        ax.set_xticks([0, 25, 50, 85, 135])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for r in range(nrows):
        axes_flat[r * ncols].set_ylabel("Macro-AUROC", fontweight="bold")
    axes_flat[0].legend(loc="lower right", fontsize=8.0)

    fig.suptitle(
        "Confound-Decoupled Phase Sensitivity Stress Test: Baseline Collapse vs. AP-Aug Recovery",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "fig2_phase_dispersion_stress_test.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_pathology_phase_vulnerability(benchmark: dict[str, Any], out_dir: Path = FIGURES_DIR) -> Path:
    """Fig 3: Per-pathology AUROC drop under 135ms all-pass dispersion (Baseline vs AP-Aug)."""
    _configure_style()
    primary = [c for c in ("ptbxl_test", "cpsc2018", "georgia", "chapman_shaoxing") if c in benchmark["cohorts"]]
    classes = list(CLASS_NAMES)

    mat_base = np.full((len(primary), len(classes)), np.nan)
    mat_ap = np.full((len(primary), len(classes)), np.nan)

    for i, cohort in enumerate(primary):
        rec_cls = (
            benchmark.get("recovery_summary", {})
            .get(cohort, {})
            .get("allpass_135ms", {})
            .get("per_class_ablation", {})
        )
        for j, cls in enumerate(classes):
            if cls in rec_cls:
                mat_base[i, j] = -100.0 * rec_cls[cls]["baseline_drop"]  # negative = AUROC loss in pts
                mat_ap[i, j] = -100.0 * rec_cls[cls]["ap_aug_drop"]

    vmax = max(12.0, float(np.nanmax(np.abs(mat_base))) if np.any(np.isfinite(mat_base)) else 12.0)
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 5.2), sharey=True, constrained_layout=True)

    for ax, mat, title in (
        (axes[0], mat_base, "A. Baseline XResNet1D-SE (135 ms Dispersion)"),
        (axes[1], mat_ap, "B. AP-Aug XResNet1D-SE (135 ms Dispersion)"),
    ):
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-vmax, vmax=vmax * 0.25, aspect="auto")
        ax.set_xticks(np.arange(len(classes)))
        ax.set_xticklabels(classes, fontweight="bold")
        ax.set_yticks(np.arange(len(primary)))
        ax.set_yticklabels([COHORT_LABELS.get(c, c).replace("\n", " ") for c in primary])
        ax.set_title(title, pad=10, fontsize=11.5)
        ax.grid(False)

        for i in range(len(primary)):
            for j in range(len(classes)):
                v = mat[i, j]
                txt = "N/A" if not np.isfinite(v) else f"{v:+.1f} pts"
                color = "white" if np.isfinite(v) and v < -vmax * 0.55 else "#0F172A"
                ax.text(j, i, txt, ha="center", va="center", fontsize=9.2, fontweight="bold", color=color)

    cbar = fig.colorbar(im, ax=axes, fraction=0.024, pad=0.02)
    cbar.set_label("AUROC Shift vs. Clean (percentage points)", fontweight="bold")
    fig.suptitle(
        "Per-Pathology Phase Vulnerability: Conduction Defects (CD) & Heart Attack (MI) Collapse Without AP-Aug",
        fontsize=13.2,
        fontweight="bold",
        color=PALETTE["navy"],
    )
    out = out_dir / "fig3_pathology_phase_vulnerability.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_waveform_and_filter_physics(
    sample_ecg_mv: np.ndarray,
    sample_label: str,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Fig 4: Visual proof of causal/all-pass phase dispersion on a REAL clinical 12-lead ECG."""
    _configure_style()
    suite = ClinicalFilterSuite(fs=float(SAMPLING_RATE))
    x_clean = sample_ecg_mv
    x_causal = suite.apply(x_clean, "causal_monitor_05_40")
    x_ap135 = suite.apply(x_clean, "allpass_135ms")
    x_zero = suite.apply(x_clean, "zero_phase_monitor")

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 7.6))
    t = np.arange(x_clean.shape[-1]) / SAMPLING_RATE
    # Zoom into a crisp 3.0-second window (seconds 2.0 to 5.0) on Lead V2 & Lead II
    sl = slice(200, 500)

    # Panel A: Lead II
    ax = axes[0, 0]
    ax.plot(t[sl], x_clean[1, sl], color=PALETTE["navy"], lw=2.0, label="Clean Native ECG")
    ax.plot(t[sl], x_zero[1, sl], color=PALETTE["slate"], lw=1.3, ls=":", label="Zero-Phase 0.5–40 Hz Control")
    ax.plot(t[sl], x_causal[1, sl], color=PALETTE["amber"], lw=1.7, ls="--", label="Causal 0.5–40 Hz Ambulance Monitor")
    ax.plot(t[sl], x_ap135[1, sl], color=PALETTE["crimson"], lw=1.7, alpha=0.9, label="Unitary All-Pass (135 ms, |H(f)|=1)")
    ax.set_title(f"A. Real Clinical ECG — Lead II ({sample_label})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel B: Precordial Lead V2 (ST-segment & QRS morphology sensitivity!)
    ax = axes[0, 1]
    ax.plot(t[sl], x_clean[7, sl], color=PALETTE["navy"], lw=2.0, label="Clean Native ECG")
    ax.plot(t[sl], x_causal[7, sl], color=PALETTE["amber"], lw=1.7, ls="--", label="Causal 0.5–40 Hz Monitor")
    ax.plot(t[sl], x_ap135[7, sl], color=PALETTE["crimson"], lw=1.7, alpha=0.9, label="Unitary All-Pass (135 ms)")
    ax.set_title("B. Lead V2 — Phase Smearing of QRS & ST-T Morphology")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude (mV)")
    ax.legend(fontsize=8.2, loc="upper right")

    # Panel C: Magnitude response |H(f)|
    ax = axes[1, 0]
    for pname, col, ls in (
        ("allpass_135ms", PALETTE["crimson"], "-"),
        ("causal_monitor_05_40", PALETTE["amber"], "--"),
        ("zero_phase_monitor", PALETTE["teal"], ":"),
    ):
        d = suite.frequency_diagnostics(pname)
        ax.plot(d["freq_hz"], d["magnitude"], color=col, lw=2.2, ls=ls, label=suite.specs[pname].display_name)
    ax.set_title("C. Filter Magnitude Response |H(f)| (All-Pass Preserves 100% Energy)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("|H(f)|")
    ax.set_xlim(0, 45)
    ax.set_ylim(-0.05, 1.15)
    ax.legend(fontsize=8.5, loc="lower left")

    # Panel D: Non-linear Group Delay tau_g(f)
    ax = axes[1, 1]
    for pname, col, ls in (
        ("allpass_135ms", PALETTE["crimson"], "-"),
        ("causal_monitor_05_40", PALETTE["amber"], "--"),
        ("causal_hpf_05", PALETTE["indigo"], "-."),
        ("zero_phase_monitor", PALETTE["teal"], ":"),
    ):
        d = suite.frequency_diagnostics(pname)
        ax.plot(d["freq_hz"], np.clip(d["group_delay_ms"], 0, 500), color=col, lw=2.2, ls=ls, label=suite.specs[pname].display_name)
    ax.axvspan(0.5, 15.0, color="#FEE2E2", alpha=0.35, label="Primary Cardiac QRS / ST-T Band (0.5–15 Hz)")
    ax.set_title("D. Non-Linear Group Delay $\\tau_g(f)$ Across Cardiac Frequencies")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Group Delay (ms)")
    ax.set_xlim(0, 25)
    ax.legend(fontsize=8.2, loc="upper right")

    for a in axes.ravel():
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle(
        "Signal Physics of Causal Hardware Filtering: Zero Magnitude Change Still Distorts QRS/ST Phase",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_dir / "fig4_waveform_and_filter_physics.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_roc_and_calibration(
    benchmark: dict[str, Any],
    preds_npz: dict[str, np.ndarray],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Fig 5: Multi-class ROC curves (Germany & External USA) + Clinical Reliability Calibration."""
    _configure_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0))
    colors = ["#0F2942", "#D62828", "#D97706", "#7C3AED", "#0B8A72", "#2563EB"]

    # Panel A: Germany PTB-XL Fold 10 ROC
    ax = axes[0]
    if "ptbxl_test_Y" in preds_npz:
        Y = preds_npz["ptbxl_test_Y"]
        P = preds_npz["ptbxl_test_ensemble_ap_aug_clean"]
        for i, cls in enumerate(CLASS_NAMES):
            fpr, tpr, _ = roc_curve(Y[:, i], P[:, i])
            auc = benchmark["cohorts"]["ptbxl_test"]["probes"]["clean"]["ensemble_ap_aug"]["per_class"][cls]["auroc"]
            ax.plot(fpr, tpr, color=colors[i], lw=2.0, label=f"{cls} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
    ax.set_title("A. Germany Held-Out Test (PTB-XL Fold 10)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: Cold USA External Test (Georgia G12EC) or Chapman-Shaoxing ROC
    ext_cohort = "georgia" if "georgia_Y" in preds_npz else "chapman_shaoxing"
    ax = axes[1]
    if f"{ext_cohort}_Y" in preds_npz:
        Y = preds_npz[f"{ext_cohort}_Y"]
        P = preds_npz[f"{ext_cohort}_ensemble_ap_aug_clean"]
        ev_classes = benchmark["cohorts"][ext_cohort]["evaluable_classes"]
        for i, cls in enumerate(CLASS_NAMES):
            if cls not in ev_classes:
                continue
            fpr, tpr, _ = roc_curve(Y[:, i], P[:, i])
            auc = benchmark["cohorts"][ext_cohort]["probes"]["clean"]["ensemble_ap_aug"]["per_class"][cls]["auroc"]
            ax.plot(fpr, tpr, color=colors[i], lw=2.0, label=f"{cls} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.9, alpha=0.5)
    ax.set_title(f"B. Cold Zero-Shot External ({COHORT_LABELS.get(ext_cohort, ext_cohort).replace(chr(10), ' ')})")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel C: Calibration Reliability Diagram on Germany PTB-XL Fold 10
    ax = axes[2]
    cal_curves = benchmark.get("calibration_curves", {}).get("ptbxl_test", {})
    for i, cls in enumerate(CLASS_NAMES):
        if cls in cal_curves:
            d = cal_curves[cls]
            ax.plot(d["confidence"], d["accuracy"], "-o", ms=4.5, lw=1.8, color=colors[i], label=cls)
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.6, label="Perfect Calibration")
    ece = benchmark["cohorts"]["ptbxl_test"]["probes"]["clean"]["ensemble_ap_aug"]["macro_ece"]
    ax.set_title(f"C. Probability Calibration (ECE = {ece:.4f})")
    ax.set_xlabel("Predicted Probability (Temperature-Scaled)")
    ax.set_ylabel("Observed Positive Frequency")
    ax.legend(loc="upper left", fontsize=8.2)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle(
        "Clinical Discrimination (ROC) and Post-Hoc Probability Calibration Across 6 Screening Targets",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "fig5_roc_and_calibration.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_subgroup_fairness(benchmark: dict[str, Any], out_dir: Path = FIGURES_DIR) -> Path:
    """Fig 6: Subgroup Fairness & ECG Machine Hardware Robustness Audit."""
    _configure_style()
    ptb_fair = benchmark.get("subgroup_fairness", {}).get("ptbxl_test", {})
    ext_name = "georgia" if "georgia" in benchmark.get("subgroup_fairness", {}) else "chapman_shaoxing"
    ext_fair = benchmark.get("subgroup_fairness", {}).get(ext_name, {})

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))

    # Panel A: Sex across Germany & External
    ax = axes[0]
    sexes = ["Male", "Female"]
    x = np.arange(len(sexes))
    w = 0.34
    v_ger = [ptb_fair.get("by_sex", {}).get(s, {}).get("macro_auroc", np.nan) for s in sexes]
    v_ext = [ext_fair.get("by_sex", {}).get(s, {}).get("macro_auroc", np.nan) for s in sexes]
    b1 = ax.bar(x - w / 2, v_ger, width=w, color=PALETTE["navy"], label="Germany (PTB-XL)")
    b2 = ax.bar(x + w / 2, v_ext, width=w, color=PALETTE["teal"], label=COHORT_LABELS.get(ext_name, ext_name).replace("\n", " "))
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(sexes)
    ax.set_ylim(0.75, 1.0)
    ax.set_ylabel("Macro-AUROC", fontweight="bold")
    ax.set_title("A. Fairness Across Biological Sex")
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel B: Age Decades
    ax = axes[1]
    ages = ["<45", "45-59", "60-74", "75+"]
    x = np.arange(len(ages))
    v_ger = [ptb_fair.get("by_age", {}).get(a, {}).get("macro_auroc", np.nan) for a in ages]
    v_ext = [ext_fair.get("by_age", {}).get(a, {}).get("macro_auroc", np.nan) for a in ages]
    b1 = ax.bar(x - w / 2, v_ger, width=w, color=PALETTE["navy"], label="Germany (PTB-XL)")
    b2 = ax.bar(x + w / 2, v_ext, width=w, color=PALETTE["teal"], label=COHORT_LABELS.get(ext_name, ext_name).replace("\n", " "))
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(ages)
    ax.set_ylim(0.75, 1.0)
    ax.set_title("B. Robustness Across Patient Age Groups")
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel C: ECG Machine Hardware Devices (PTB-XL Schiller devices)
    ax = axes[2]
    devs = ptb_fair.get("by_device", {})
    if devs:
        d_names = list(devs.keys())[:6]
        d_vals = [devs[d]["macro_auroc"] for d in d_names]
        d_ns = [devs[d]["n"] for d in d_names]
        y_pos = np.arange(len(d_names))
        bars = ax.barh(y_pos, d_vals, color=PALETTE["indigo"], alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{d}\n(n={n})" for d, n in zip(d_names, d_ns)], fontsize=8.5)
        ax.set_xlim(0.80, 1.0)
        for bar, v in zip(bars, d_vals):
            ax.text(v + 0.003, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Macro-AUROC")
    ax.set_title("C. Consistency Across Hospital ECG Hardware")

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle(
        "Clinical Fairness & Hardware Audit: Demographic and ECG Machine Stratification",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = out_dir / "fig6_subgroup_fairness_audit.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_gradcam_clinical_gallery(
    gallery_items: list[dict[str, Any]],
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Fig 7: 12-Lead Clinical Grad-CAM Gallery on REAL cases (MI, AFIB, CD, HYP)."""
    _configure_style()
    n = len(gallery_items)
    fig, axes = plt.subplots(n, 2, figsize=(14.5, 3.1 * n), gridspec_kw={"width_ratios": [3.2, 1.1]})
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, item in enumerate(gallery_items):
        ax_sig = axes[row_idx, 0]
        ax_bar = axes[row_idx, 1]

        sig = item["signal_mv"]  # (12, 1000)
        cam = item["temporal_cam"]  # (1000,)
        lead_imp = item["lead_importance"]  # (12,)
        top_lead_idx = int(np.argmax(lead_imp))
        lead_name = CANONICAL_LEADS[top_lead_idx]
        t = np.arange(sig.shape[-1]) / SAMPLING_RATE

        # Hospital ECG paper background styling
        ax_sig.set_facecolor(PALETTE["paper_bg"])
        # Paint temporal Grad-CAM attention intensity bands behind waveform
        for k in range(0, len(t) - 2, 2):
            alpha = float(cam[k]) * 0.42
            if alpha > 0.04:
                ax_sig.axvspan(t[k], t[k + 2], color="#EF4444", alpha=alpha, lw=0)

        ax_sig.plot(t, sig[top_lead_idx], color="#0F172A", lw=1.35)
        ax_sig.set_xlim(0, 10)
        ax_sig.set_ylabel(f"Lead {lead_name}\n(mV)", fontweight="bold")
        ax_sig.set_title(
            f"{item['title']}  |  Pred {item['target_class']} = {item['pred_prob']*100:.1f}%  (Top Lead: {lead_name})",
            loc="left",
            fontsize=10.0,
        )
        if row_idx == n - 1:
            ax_sig.set_xlabel("Time (seconds) — Shaded Red = 1D Grad-CAM Clinical Attribution")

        # Anatomical 12-lead importance bar chart
        y_pos = np.arange(12)
        bar_cols = [PALETTE["crimson"] if k == top_lead_idx else PALETTE["navy"] for k in range(12)]
        ax_bar.barh(y_pos, lead_imp * 100.0, color=bar_cols, alpha=0.88)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(CANONICAL_LEADS, fontsize=8.0)
        ax_bar.invert_yaxis()
        ax_bar.set_title("12-Lead Attribution (%)", fontsize=9.8)
        if row_idx == n - 1:
            ax_bar.set_xlabel("Share (%)")
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

    fig.suptitle(
        "Explainable Cardiology: 1D Grad-CAM & 12-Lead Anatomical Attribution on Real Hospital ECGs",
        fontsize=13.5,
        fontweight="bold",
        color=PALETTE["navy"],
        y=0.995,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    out = out_dir / "fig7_gradcam_clinical_gallery.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out

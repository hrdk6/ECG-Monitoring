"""Step 4: Train deep 12-lead ECG models STRICTLY on Germany (PTB-XL Folds 1-8) using Intel Arc XPU.

Trains 3 models with strict patient-disjoint validation (Fold 9) and ZERO access to Fold 10
or any external hospital cohort:
  1. `xresnet1d_baseline`: XResNet1D-SE with standard physiological augmentations (NO phase aug)
  2. `xresnet1d_ap_aug`:   IDENTICAL XResNet1D-SE + seed + hyperparams + Stochastic All-Pass
                           Phase Augmentation (AP-Aug) — pure controlled scientific ablation!
  3. `inception1d_ap_aug`: Diverse SE-InceptionTime-1D (multi-scale kernels 5/11/21/41) + AP-Aug
                           for our Calibrated Dual-Architecture Clinical Ensemble.

Fits per-class Temperature Scaling & high-sensitivity screening thresholds strictly on Fold 9!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from cardioguard.config import (
    CHECKPOINTS_DIR,
    CLASS_NAMES,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    SAMPLING_RATE,
    ensure_directories,
)
from cardioguard.data.dataset import ECGDataset, load_cohort_arrays, load_normalization_stats
from cardioguard.evaluation.metrics import compute_multilabel_metrics
from cardioguard.models.calibration import ClinicalCalibrator, sigmoid
from cardioguard.models.inception1d import SEInception1D
from cardioguard.models.xresnet1d import XResNet1DSE
from cardioguard.signal.phase_aug import StochasticAllPassAugmenter


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.xpu.is_available():
        torch.xpu.manual_seed_all(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    use_amp = device.type in ("xpu", "cuda")
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(xb)
        all_logits.append(logits.float().cpu().numpy())
        all_targets.append(yb.numpy())
    return np.concatenate(all_logits, axis=0), np.concatenate(all_targets, axis=0)


def train_single_model(
    run_name: str,
    arch: str,
    use_ap_aug: bool,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    seed_everything(seed)
    if arch == "xresnet1d_se":
        model_kwargs: dict[str, Any] = {
            "base_channels": 48,
            "blocks_per_stage": (2, 2, 2, 2),
            "dropout": 0.25,
        }
        model: nn.Module = XResNet1DSE(**model_kwargs)
    elif arch == "se_inception1d":
        model_kwargs = {
            "nb_filters": 32,
            "bottleneck_ch": 32,
            "kernel_sizes": (5, 11, 21, 41),
            "dropout": 0.25,
        }
        model = SEInception1D(**model_kwargs)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model = model.to(device)
    use_amp = device.type in ("xpu", "cuda")
    amp_dtype = torch.bfloat16

    ap_aug = (
        StochasticAllPassAugmenter(
            fs=float(SAMPLING_RATE),
            p_apply=0.85,
            max_first_order=2,
            max_biquads=3,
            a1_range=(0.15, 0.90),
            r2_range=(0.20, 0.90),
            freq_range_hz=(0.5, 35.0),
        )
        if use_ap_aug
        else None
    )

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        div_factor=10.0,
        final_div_factor=200.0,
    )

    print(
        f"\n{'='*72}\n"
        f"[train] {run_name} | arch={arch} | params={n_params:,} | AP-Aug={use_ap_aug} | "
        f"device={device} (bf16={use_amp}) | epochs={epochs}\n"
        f"{'='*72}",
        flush=True,
    )

    best_val_auroc = -1.0
    best_epoch = 0
    best_val_logits: np.ndarray | None = None
    best_val_targets: np.ndarray | None = None
    ckpt_path = CHECKPOINTS_DIR / f"{run_name}.pt"
    history: list[dict[str, float]] = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for xb, yb in train_loader:
            if ap_aug is not None:
                # Apply exact unitary rational all-pass phase augmentation on CPU batch (~0.8 ms)
                xb = ap_aug(xb)
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            n_batches += 1

        train_loss = running_loss / max(n_batches, 1)

        val_logits, val_targets = predict_logits(model, val_loader, device)
        val_probs = sigmoid(val_logits)
        val_m = compute_multilabel_metrics(val_targets, val_probs)
        val_auroc = float(val_m["macro_auroc"])
        val_super5 = float(val_m["macro_auroc_super5"])
        ep_sec = time.time() - t_ep

        history.append(
            {
                "epoch": epoch,
                "lr": round(optimizer.param_groups[0]["lr"], 6),
                "train_loss": round(train_loss, 5),
                "val_macro_auroc": round(val_auroc, 5),
                "val_super5_auroc": round(val_super5, 5),
                "epoch_sec": round(ep_sec, 2),
            }
        )

        marker = ""
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_val_logits = val_logits.copy()
            best_val_targets = val_targets.copy()
            torch.save(
                {
                    "run_name": run_name,
                    "arch": arch,
                    "model_kwargs": model_kwargs,
                    "use_ap_aug": use_ap_aug,
                    "seed": seed,
                    "epoch": epoch,
                    "val_macro_auroc": best_val_auroc,
                    "val_super5_auroc": val_super5,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            marker = "  <-- BEST"

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs or marker:
            print(
                f"  Epoch {epoch:02d}/{epochs} ({ep_sec:4.1f}s) | "
                f"loss={train_loss:.4f} | val_AUROC={val_auroc:.4f} "
                f"(5-super={val_super5:.4f}){marker}",
                flush=True,
            )

    assert best_val_logits is not None and best_val_targets is not None
    # Fit post-hoc temperature scaling & clinical screening thresholds STRICTLY on Fold 9 Val!
    calibrator = ClinicalCalibrator.fit(best_val_logits, best_val_targets)
    calibrator.save(CHECKPOINTS_DIR / f"{run_name}_calibrator.json")

    cal_probs = calibrator.calibrate_probs(best_val_logits)
    cal_m = compute_multilabel_metrics(
        best_val_targets,
        cal_probs,
        f1_thresholds=calibrator.f1_thresholds,
        high_sens_thresholds=calibrator.high_sens_thresholds,
    )
    total_sec = time.time() - t_start
    print(
        f"[train] Finished {run_name} in {total_sec:.1f}s | best_ep={best_epoch} | "
        f"Val AUROC={cal_m['macro_auroc']:.4f} | ECE={cal_m['macro_ece']:.4f}"
    )

    return {
        "run_name": run_name,
        "arch": arch,
        "use_ap_aug": use_ap_aug,
        "seed": seed,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "train_seconds": round(total_sec, 1),
        "val_metrics_calibrated": cal_m,
        "history": history,
        "val_logits": best_val_logits,
        "val_targets": best_val_targets,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train deep ECG models strictly on PTB-XL Germany.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    args = parser.parse_args()

    ensure_directories()
    device = select_device()
    print(f"[train] Using compute device: {device}")
    if device.type == "xpu":
        print(f"[train] Intel Arc GPU: {torch.xpu.get_device_name(0)}")

    lead_mean, lead_std = load_normalization_stats(PROCESSED_DATA_DIR)
    X_tr, Y_tr, _ = load_cohort_arrays("ptbxl_train", PROCESSED_DATA_DIR)
    X_va, Y_va, _ = load_cohort_arrays("ptbxl_val", PROCESSED_DATA_DIR)

    train_ds = ECGDataset(X_tr, Y_tr, lead_mean, lead_std, augment_physio=True, preload_float32=True)
    val_ds = ECGDataset(X_va, Y_va, lead_mean, lead_std, augment_physio=False, preload_float32=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=False,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    runs_spec = [
        ("xresnet1d_baseline", "xresnet1d_se", False, 42),
        ("xresnet1d_ap_aug", "xresnet1d_se", True, 42),
        ("inception1d_ap_aug", "se_inception1d", True, 137),
    ]

    summary: dict[str, Any] = {"device": str(device), "runs": {}}
    val_logits_map: dict[str, np.ndarray] = {}
    val_targets_ref: np.ndarray | None = None

    for run_name, arch, use_ap, seed in runs_spec:
        res = train_single_model(
            run_name=run_name,
            arch=arch,
            use_ap_aug=use_ap,
            seed=seed,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
        )
        val_logits_map[run_name] = res.pop("val_logits")
        val_targets_ref = res.pop("val_targets")
        summary["runs"][run_name] = res

    # Fit Calibrator for the Dual-Architecture AP-Aug Ensemble strictly on Fold 9 Val!
    assert val_targets_ref is not None
    ens_val_logits = 0.55 * val_logits_map["xresnet1d_ap_aug"] + 0.45 * val_logits_map["inception1d_ap_aug"]
    ens_cal = ClinicalCalibrator.fit(ens_val_logits, val_targets_ref)
    ens_cal.save(CHECKPOINTS_DIR / "ensemble_ap_aug_calibrator.json")
    ens_val_probs = ens_cal.calibrate_probs(ens_val_logits)
    ens_m = compute_multilabel_metrics(
        val_targets_ref,
        ens_val_probs,
        f1_thresholds=ens_cal.f1_thresholds,
        high_sens_thresholds=ens_cal.high_sens_thresholds,
    )
    summary["ensemble_ap_aug_val"] = ens_m
    print(
        f"\n[ensemble] CardioGuard AP-Aug Ensemble Val Macro-AUROC={ens_m['macro_auroc']:.4f} "
        f"(5-super={ens_m['macro_auroc_super5']:.4f}) | ECE={ens_m['macro_ece']:.4f}"
    )

    out_path = METRICS_DIR / "training_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved training history & val metrics -> {out_path}")


if __name__ == "__main__":
    main()

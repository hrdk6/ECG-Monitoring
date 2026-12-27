"""Step 3: Train classical physiological-feature LightGBM baseline strictly on PTB-XL Germany (Folds 1-8)."""

from __future__ import annotations

import json
import time
import warnings

import joblib
import lightgbm as lgb
import numpy as np

from cardioguard.config import CHECKPOINTS_DIR, CLASS_NAMES, METRICS_DIR, PROCESSED_DATA_DIR, ensure_directories
from cardioguard.data.dataset import load_cohort_arrays
from cardioguard.evaluation.metrics import compute_multilabel_metrics
from cardioguard.signal.features import extract_ecg_features_batch

warnings.filterwarnings("ignore", category=UserWarning)


def main() -> None:
    ensure_directories()
    t0 = time.time()
    print("[lgbm] Loading PTB-XL Germany Train (Folds 1-8) and Val (Fold 9)...")
    X_tr, Y_tr, _ = load_cohort_arrays("ptbxl_train", PROCESSED_DATA_DIR)
    X_va, Y_va, _ = load_cohort_arrays("ptbxl_val", PROCESSED_DATA_DIR)

    print(f"[lgbm] Extracting 134 clinical ECG features (train={len(X_tr)}, val={len(X_va)})...")
    F_tr = extract_ecg_features_batch(np.asarray(X_tr, dtype=np.float32))
    F_va = extract_ecg_features_batch(np.asarray(X_va, dtype=np.float32))

    # Cache val/train extracted features for fast reuse
    np.save(PROCESSED_DATA_DIR / "ptbxl_train_feats.npy", F_tr)
    np.save(PROCESSED_DATA_DIR / "ptbxl_val_feats.npy", F_va)

    models: dict[str, lgb.LGBMClassifier] = {}
    val_probs = np.zeros_like(Y_va, dtype=np.float32)

    for i, cls in enumerate(CLASS_NAMES):
        clf = lgb.LGBMClassifier(
            n_estimators=600,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.8,
            subsample=0.8,
            subsample_freq=1,
            min_child_samples=30,
            reg_alpha=0.5,
            reg_lambda=1.0,
            random_state=42 + i,
            n_jobs=-1,
            verbose=-1,
        )
        clf.fit(
            F_tr,
            Y_tr[:, i].astype(int),
            eval_set=[(F_va, Y_va[:, i].astype(int))],
            callbacks=[lgb.early_stopping(40, verbose=False)],
        )
        val_probs[:, i] = clf.predict_proba(F_va)[:, 1]
        models[cls] = clf
        print(f"  [lgbm] Trained {cls:4s} (best_iter={clf.best_iteration_})")

    val_metrics = compute_multilabel_metrics(Y_va, val_probs)
    out_path = CHECKPOINTS_DIR / "lightgbm_baseline.joblib"
    joblib.dump({"models": models, "val_metrics": val_metrics}, out_path)

    dt = time.time() - t0
    print(
        f"\n[lgbm] Done in {dt:.1f}s | PTB-XL Val Macro-AUROC={val_metrics['macro_auroc']:.4f} "
        f"(5-super={val_metrics['macro_auroc_super5']:.4f})"
    )
    for cls in CLASS_NAMES:
        print(f"  {cls:4s}: AUROC={val_metrics['per_class'][cls]['auroc']:.4f}")
    (METRICS_DIR / "lightgbm_val_summary.json").write_text(
        json.dumps(val_metrics, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

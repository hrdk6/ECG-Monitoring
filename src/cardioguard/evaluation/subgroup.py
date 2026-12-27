"""Clinical subgroup fairness and hardware-device robustness auditing."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd

from cardioguard.evaluation.metrics import compute_multilabel_metrics


def audit_subgroups(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    meta_df: pd.DataFrame,
    eval_classes: Sequence[str],
    min_group_size: int = 80,
) -> dict[str, Any]:
    """Stratify model performance by Age Decade, Biological Sex, and ECG Device/Hardware."""
    results: dict[str, Any] = {}

    # 1) Sex audit
    if "sex_label" in meta_df.columns:
        sex_audit: dict[str, Any] = {}
        for sex in ("Male", "Female"):
            mask = (meta_df["sex_label"] == sex).to_numpy()
            if int(mask.sum()) >= min_group_size:
                m = compute_multilabel_metrics(y_true[mask], y_prob[mask], eval_classes=eval_classes)
                sex_audit[sex] = {
                    "n": int(mask.sum()),
                    "macro_auroc": m["macro_auroc"],
                    "per_class_auroc": {
                        c: v["auroc"] for c, v in m["per_class"].items() if v.get("evaluable")
                    },
                }
        results["by_sex"] = sex_audit

    # 2) Age group audit
    if "age" in meta_df.columns:
        ages = pd.to_numeric(meta_df["age"], errors="coerce")
        bins = [
            ("<45", (ages >= 1) & (ages < 45)),
            ("45-59", (ages >= 45) & (ages < 60)),
            ("60-74", (ages >= 60) & (ages < 75)),
            ("75+", (ages >= 75) & (ages <= 115)),
        ]
        age_audit: dict[str, Any] = {}
        for label, mask_s in bins:
            mask = mask_s.fillna(False).to_numpy()
            if int(mask.sum()) >= min_group_size:
                m = compute_multilabel_metrics(y_true[mask], y_prob[mask], eval_classes=eval_classes)
                age_audit[label] = {
                    "n": int(mask.sum()),
                    "macro_auroc": m["macro_auroc"],
                    "per_class_auroc": {
                        c: v["auroc"] for c, v in m["per_class"].items() if v.get("evaluable")
                    },
                }
        results["by_age"] = age_audit

    # 3) ECG Hardware Device audit (available on PTB-XL Germany)
    if "device" in meta_df.columns:
        dev_audit: dict[str, Any] = {}
        top_devs = meta_df["device"].value_counts()
        for dev_name, cnt in top_devs.items():
            if int(cnt) < min_group_size:
                continue
            mask = (meta_df["device"] == dev_name).to_numpy()
            m = compute_multilabel_metrics(y_true[mask], y_prob[mask], eval_classes=eval_classes)
            dev_audit[str(dev_name)] = {
                "n": int(mask.sum()),
                "macro_auroc": m["macro_auroc"],
                "per_class_auroc": {
                    c: v["auroc"] for c, v in m["per_class"].items() if v.get("evaluable")
                },
            }
        results["by_device"] = dev_audit

    # 4) Recording duration audit (important for CPSC 2018: >=10s standard clips vs <10s)
    if "duration_sec" in meta_df.columns:
        dur = pd.to_numeric(meta_df["duration_sec"], errors="coerce")
        dur_audit: dict[str, Any] = {}
        for label, mask_s in (("<10s", dur < 9.95), (">=10s (Standard)", dur >= 9.95)):
            mask = mask_s.fillna(False).to_numpy()
            if int(mask.sum()) >= min_group_size:
                m = compute_multilabel_metrics(y_true[mask], y_prob[mask], eval_classes=eval_classes)
                dur_audit[label] = {
                    "n": int(mask.sum()),
                    "macro_auroc": m["macro_auroc"],
                    "per_class_auroc": {
                        c: v["auroc"] for c, v in m["per_class"].items() if v.get("evaluable")
                    },
                }
        if dur_audit:
            results["by_duration"] = dur_audit

    return results

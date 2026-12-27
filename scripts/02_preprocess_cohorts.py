"""Step 2: Preprocess all real multi-country clinical cohorts into standardized 100 Hz tensors."""

from __future__ import annotations

import json
from pathlib import Path

from cardioguard.config import (
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ensure_directories,
)
from cardioguard.data.preprocess import (
    preprocess_ptbxl,
    preprocess_wfdb_external_cohort,
)


def _find_subdir(root: Path, target_name: str) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_dir() and p.name.lower() == target_name.lower()]


def main() -> None:
    ensure_directories()
    summary: dict[str, object] = {}

    # 1. PTB-XL (Germany — Train folds 1-8, Val fold 9, Internal Test fold 10; ZERO patient overlap)
    summary["ptbxl"] = preprocess_ptbxl(RAW_DATA_DIR / "ptb-xl", PROCESSED_DATA_DIR, num_workers=8)

    # 2. CPSC 2018 (China, 11 hospitals)
    cpsc_dirs = _find_subdir(RAW_DATA_DIR / "challenge-2020", "cpsc_2018")
    if cpsc_dirs:
        summary["cpsc2018"] = preprocess_wfdb_external_cohort(
            "cpsc2018", cpsc_dirs, PROCESSED_DATA_DIR, num_workers=8
        )

    # 3. CPSC 2018 + Extra (China, includes ~1,500 real Chinese Heart Attack / MI cases!)
    cpsc_extra_dirs = _find_subdir(RAW_DATA_DIR / "challenge-2020", "cpsc_2018_extra")
    if cpsc_dirs and cpsc_extra_dirs:
        summary["cpsc2018_plus_extra"] = preprocess_wfdb_external_cohort(
            "cpsc2018_plus_extra", cpsc_dirs + cpsc_extra_dirs, PROCESSED_DATA_DIR, num_workers=8
        )

    # 4. Georgia G12EC (USA, Emory University)
    ga_dirs = _find_subdir(RAW_DATA_DIR / "challenge-2020", "georgia")
    if ga_dirs:
        summary["georgia"] = preprocess_wfdb_external_cohort(
            "georgia", ga_dirs, PROCESSED_DATA_DIR, num_workers=8
        )

    # 5. Chapman-Shaoxing (China) — JS00001..JS10646 (folders 01..11) and optionally full Ningbo
    ea_root = RAW_DATA_DIR / "ecg-arrhythmia"
    if ea_root.exists():
        all_hea = list(ea_root.rglob("*.hea"))
        if all_hea:
            # Separate Chapman-Shaoxing (JS00001..JS10646, where AFIB=164889003 is annotated)
            def is_chapman_shaoxing(p: Path) -> bool:
                stem = p.stem.upper()
                if stem.startswith("JS") and stem[2:].isdigit():
                    return int(stem[2:]) <= 10646
                return True

            summary["chapman_shaoxing"] = preprocess_wfdb_external_cohort(
                "chapman_shaoxing",
                [ea_root],
                PROCESSED_DATA_DIR,
                num_workers=8,
                file_filter=is_chapman_shaoxing,
            )
            # If Ningbo records (> JS10646) were also downloaded, preprocess full 45k cohort too!
            has_ningbo = any(
                p.stem.upper().startswith("JS")
                and p.stem[2:].isdigit()
                and int(p.stem[2:]) > 10646
                for p in all_hea
            )
            if has_ningbo:
                summary["chapman_ningbo"] = preprocess_wfdb_external_cohort(
                    "chapman_ningbo", [ea_root], PROCESSED_DATA_DIR, num_workers=8
                )

    out_json = METRICS_DIR / "dataset_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full cohort dataset summary -> {out_json}")


if __name__ == "__main__":
    main()

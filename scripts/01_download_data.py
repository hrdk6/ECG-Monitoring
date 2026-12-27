"""Step 1: Download 100% real multi-country clinical 12-lead ECG cohorts from PhysioNet.

Cohorts downloaded:
  1. PTB-XL v1.0.3 (Germany) — 21,837 12-lead ECGs from 18,885 patients (100 Hz + full metadata)
  2. CPSC 2018 + CPSC-Extra (China, 11 hospitals) — ~10,330 clinical 12-lead ECGs
  3. Georgia G12EC (USA, Emory University) — 10,344 routine clinical 12-lead ECGs
  4. Chapman-Shaoxing (China) — real 10-second 12-lead hospital ECGs (optional full Ningbo too!)
"""

from __future__ import annotations

import argparse

from cardioguard.config import RAW_DATA_DIR, ensure_directories
from cardioguard.data.download import (
    download_challenge_external_cohorts,
    download_chapman_shaoxing,
    download_ptbxl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real PhysioNet ECG cohorts.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel HTTP Range streams")
    parser.add_argument(
        "--chapman-full",
        action="store_true",
        help="Download all 45,152 Chapman-Shaoxing + Ningbo records (default: Chapman-Shaoxing ~10.6k or full)",
    )
    parser.add_argument("--skip-ptbxl", action="store_true")
    parser.add_argument("--skip-challenge", action="store_true")
    parser.add_argument("--skip-chapman", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    if not args.skip_ptbxl:
        download_ptbxl(RAW_DATA_DIR, num_workers=args.workers)
    if not args.skip_challenge:
        download_challenge_external_cohorts(
            RAW_DATA_DIR, include_cpsc_extra=True, num_workers=args.workers
        )
    if not args.skip_chapman:
        download_chapman_shaoxing(
            RAW_DATA_DIR, chapman_only=not args.chapman_full, num_workers=args.workers
        )
    print("\n[DONE] All requested real PhysioNet clinical ECG cohorts downloaded cleanly.")


if __name__ == "__main__":
    main()

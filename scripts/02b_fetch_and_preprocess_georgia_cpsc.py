"""Download and preprocess Georgia G12EC (USA), CPSC 2018 (China), and CPSC-Extra (China) from HuggingFace Pryzl/ECG.

Uses fast 12-stream parallel HTTP Range downloads from HuggingFace CDN (official PhysioNet
CinC 2020/2021 500 Hz physical-mV canonical 12-lead signals prepared by the PTB-XL benchmark
schema), resamples cleanly to canonical 100 Hz (12 x 1000) via anti-aliased polyphase
resampling, harmonizes labels, saves compact float16 cohorts, and cleans up giant raw 500 Hz
temporary memmap buffers to keep disk tidy.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import signal as sp_signal
from tqdm import tqdm

from cardioguard.config import (
    CLASS_NAMES,
    CLIP_MV,
    METRICS_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SAMPLING_RATE,
    SEQ_LEN,
    ensure_directories,
)
from cardioguard.data.download import download_file_parallel
from cardioguard.data.snomed_mapping import map_text_diagnoses_to_targets

# Compatibility shim for Python 3.13 pathlib pickles loaded under Python 3.12 on Windows
sys.modules["pathlib._local"] = pathlib
pathlib.PosixPath = pathlib.PurePosixPath  # type: ignore[misc]

HF_BASE = "https://huggingface.co/datasets/Pryzl/ECG/resolve/main"


def _process_one_slice(args: tuple[np.ndarray, int]) -> np.ndarray | None:
    """Convert raw (T_500, 12) physical mV slice -> canonical (12, 1000) 100 Hz float16."""
    sig_tc, orig_fs = args
    x = np.asarray(sig_tc, dtype=np.float32).T  # (12, T_500)
    if x.shape[0] != 12 or x.shape[1] < orig_fs:
        return None
    bad = ~np.isfinite(x)
    if bad.any():
        if bad.mean() > 0.05:
            return None
        x = np.where(bad, 0.0, x)
    if float(np.std(x)) < 1e-5:
        return None

    # Anti-aliased polyphase resampling 500 Hz -> 100 Hz (exact factor 1/5)
    if orig_fs != SAMPLING_RATE:
        from math import gcd

        g = gcd(orig_fs, SAMPLING_RATE)
        x = sp_signal.resample_poly(x, up=SAMPLING_RATE // g, down=orig_fs // g, axis=-1).astype(np.float32)

    # Center-crop or edge-pad to exact 10.0 s (1000 samples)
    T = x.shape[-1]
    if T > SEQ_LEN:
        start = (T - SEQ_LEN) // 2
        x = x[:, start : start + SEQ_LEN]
    elif T < SEQ_LEN:
        pad_total = SEQ_LEN - T
        pl = pad_total // 2
        pr = pad_total - pl
        x = np.pad(x, ((0, 0), (pl, pr)), mode="edge")

    # Zero-phase per-lead median DC offset removal + physical clip
    x = x - np.median(x, axis=-1, keepdims=True)
    x = np.clip(x, -CLIP_MV, CLIP_MV).astype(np.float16)
    return x


def _norm_sex(val: Any) -> str:
    s = str(val).strip().lower()
    if s in ("male", "m", "0"):
        return "Male"
    if s in ("female", "f", "1"):
        return "Female"
    return "Unknown"


def fetch_and_preprocess_cohort(
    remote_name: str,
    out_cohort_name: str,
    num_workers: int = 12,
    cleanup_raw_memmap: bool = True,
) -> dict[str, Any]:
    out_x_path = PROCESSED_DATA_DIR / f"{out_cohort_name}_X.npy"
    if out_x_path.exists():
        Y = np.load(PROCESSED_DATA_DIR / f"{out_cohort_name}_Y.npy")
        counts = {cls: int(Y[:, i].sum()) for i, cls in enumerate(CLASS_NAMES)}
        print(f"[{out_cohort_name}] Already preprocessed (N={len(Y)}), skipping download.")
        return {"n_records": int(len(Y)), "class_counts": counts}

    raw_dir = RAW_DATA_DIR / "pryzl_meta" / remote_name
    raw_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("df_memmap.pkl", "memmap_meta.npz"):
        p = raw_dir / fn
        if not p.exists():
            r = requests.get(f"{HF_BASE}/{remote_name}/{fn}", timeout=60)
            r.raise_for_status()
            p.write_bytes(r.content)

    memmap_path = raw_dir / "memmap_0.npy"
    download_file_parallel(
        url=f"{HF_BASE}/{remote_name}/memmap_0.npy",
        dest=memmap_path,
        num_workers=num_workers,
        chunk_size=8 * 1024 * 1024,
    )

    t0 = time.time()
    df = pd.read_pickle(raw_dir / "df_memmap.pkl")
    meta = np.load(raw_dir / "memmap_meta.npz", allow_pickle=True)
    starts = meta["start"]
    lengths = meta["length"]
    shape = tuple(int(v) for v in meta["shape"][0])
    orig_fs = int(meta["meta"].item()["fs"])
    assert meta["meta"].item()["channel_itos"] == "canonical"

    mm = np.memmap(memmap_path, dtype=np.float32, mode="r", shape=shape)
    print(f"[{out_cohort_name}] Resampling {len(df)} real 500 Hz ECGs -> 100 Hz...")

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    rows: list[dict[str, Any]] = []
    dropped = 0

    # Process in clean streaming chunks to keep RAM usage low
    chunk = 512
    with ThreadPoolExecutor(max_workers=8) as pool:
        for base_i in tqdm(range(0, len(df), chunk), desc=out_cohort_name):
            end_i = min(base_i + chunk, len(df))
            tasks = []
            for idx in range(base_i, end_i):
                s = int(starts[idx])
                ln = int(lengths[idx])
                tasks.append((np.array(mm[s : s + ln], copy=True), orig_fs))
            processed = list(pool.map(_process_one_slice, tasks))

            for offset, x16 in enumerate(processed):
                idx = base_i + offset
                if x16 is None:
                    dropped += 1
                    continue
                row_df = df.iloc[idx]
                labels = row_df["label"] if isinstance(row_df["label"], (list, np.ndarray)) else []
                y = map_text_diagnoses_to_targets(labels)
                dur = float(lengths[idx]) / float(orig_fs)
                age = pd.to_numeric(row_df.get("age", np.nan), errors="coerce")
                xs.append(x16)
                ys.append(y)
                rows.append(
                    {
                        "record_id": f"{out_cohort_name}_{idx:05d}",
                        "age": float(age) if pd.notna(age) else np.nan,
                        "sex_label": _norm_sex(row_df.get("sex", "Unknown")),
                        "orig_fs": float(orig_fs),
                        "duration_sec": dur,
                        "dx_labels": ",".join(str(l) for l in labels),
                        "cohort": out_cohort_name,
                    }
                )

    del mm  # Close memmap handle before optional deletion on Windows!

    X_arr = np.stack(xs, axis=0).astype(np.float16)
    Y_arr = np.stack(ys, axis=0).astype(np.float32)
    meta_df = pd.DataFrame(rows)
    for i, cls in enumerate(CLASS_NAMES):
        meta_df[f"y_{cls}"] = Y_arr[:, i].astype(np.int8)

    np.save(PROCESSED_DATA_DIR / f"{out_cohort_name}_X.npy", X_arr)
    np.save(PROCESSED_DATA_DIR / f"{out_cohort_name}_Y.npy", Y_arr)
    meta_df.to_parquet(PROCESSED_DATA_DIR / f"{out_cohort_name}_meta.parquet", index=False)

    if cleanup_raw_memmap and memmap_path.exists():
        try:
            memmap_path.unlink()
            print(f"[{out_cohort_name}] Cleaned up raw temporary 500 Hz buffer ({memmap_path.name}).")
        except OSError as e:
            print(f"[{out_cohort_name}] Note: could not unlink temp buffer: {e}")

    counts = {cls: int(Y_arr[:, i].sum()) for i, cls in enumerate(CLASS_NAMES)}
    dur_10s = int((meta_df["duration_sec"] >= 9.95).sum())
    print(
        f"[{out_cohort_name}] Done in {time.time() - t0:.1f}s | N={len(X_arr)} "
        f"(dropped {dropped}, >=10s: {dur_10s}) | counts={counts}"
    )
    return {
        "n_records": int(len(X_arr)),
        "dropped": dropped,
        "n_ge_10s": dur_10s,
        "class_counts": counts,
    }


def build_cpsc_plus_extra() -> dict[str, Any]:
    """Concatenate CPSC 2018 + CPSC-Extra into unified Chinese multi-hospital cohort with MI labels."""
    X1 = np.load(PROCESSED_DATA_DIR / "cpsc2018_X.npy")
    Y1 = np.load(PROCESSED_DATA_DIR / "cpsc2018_Y.npy")
    M1 = pd.read_parquet(PROCESSED_DATA_DIR / "cpsc2018_meta.parquet")

    X2 = np.load(PROCESSED_DATA_DIR / "cpsc_extra_X.npy")
    Y2 = np.load(PROCESSED_DATA_DIR / "cpsc_extra_Y.npy")
    M2 = pd.read_parquet(PROCESSED_DATA_DIR / "cpsc_extra_meta.parquet")

    X = np.concatenate([X1, X2], axis=0)
    Y = np.concatenate([Y1, Y2], axis=0)
    M = pd.concat([M1, M2], ignore_index=True)
    M["cohort"] = "cpsc2018_plus_extra"

    np.save(PROCESSED_DATA_DIR / "cpsc2018_plus_extra_X.npy", X)
    np.save(PROCESSED_DATA_DIR / "cpsc2018_plus_extra_Y.npy", Y)
    M.to_parquet(PROCESSED_DATA_DIR / "cpsc2018_plus_extra_meta.parquet", index=False)

    counts = {cls: int(Y[:, i].sum()) for i, cls in enumerate(CLASS_NAMES)}
    print(f"[cpsc2018_plus_extra] Saved combined N={len(X)} | counts={counts}")
    return {"n_records": int(len(X)), "class_counts": counts}


def main() -> None:
    ensure_directories()
    summary: dict[str, Any] = {}
    summary_path = METRICS_DIR / "dataset_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for remote, local in (
        ("georgia", "georgia"),
        ("cpsc2018", "cpsc2018"),
        ("cpsc_extra", "cpsc_extra"),
    ):
        summary[local] = fetch_and_preprocess_cohort(remote, local, num_workers=12, cleanup_raw_memmap=True)

    summary["cpsc2018_plus_extra"] = build_cpsc_plus_extra()
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Updated complete multi-country dataset summary -> {summary_path}")


if __name__ == "__main__":
    main()

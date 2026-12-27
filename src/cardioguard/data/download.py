"""High-speed, resumable multi-connection downloader & selective ZIP extractor for PhysioNet cohorts.

Uses HTTP Range requests to:
  1. Download PTB-XL 1.0.3 (100 Hz records + clinical metadata CSVs directly via remotezip OR full ZIP).
  2. Download ONLY the needed external hospital cohorts from PhysioNet Challenge 2020
     (`cpsc_2018/`, `cpsc_2018_extra/`, `georgia/`), skipping the redundant 1.6 GB duplicate `ptb-xl/`.
  3. Download Chapman-Shaoxing & Ningbo (`ecg-arrhythmia-1.0.0.zip`) with multi-stream parallel
     HTTP Range chunks + resumability.

Zero synthetic data is ever generated; every file comes verbatim from official PhysioNet S3/HTTPS servers.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import zipfile
from typing import Callable

import requests
from remotezip import RemoteZip
from tqdm import tqdm

from cardioguard.config import PHYSIONET_URLS, RAW_DATA_DIR


def download_file_parallel(
    url: str,
    dest: Path,
    num_workers: int = 8,
    chunk_size: int = 4 * 1024 * 1024,
) -> Path:
    """Download a large file via parallel HTTP Range requests with resume support."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    head = session.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url
    total_size = int(head.headers.get("Content-Length", "0"))
    accept_ranges = head.headers.get("Accept-Ranges", "").lower()

    if dest.exists() and total_size > 0 and dest.stat().st_size == total_size:
        print(f"[download] Already complete: {dest.name} ({total_size / 1e6:.1f} MB)")
        return dest

    if total_size == 0 or accept_ranges != "bytes":
        # Fallback single-stream download
        print(f"[download] Streaming {dest.name}...")
        with session.get(final_url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as f, tqdm(
                total=total_size or None, unit="B", unit_scale=True, desc=dest.name
            ) as pbar:
                for blk in r.iter_content(chunk_size=1024 * 1024):
                    if blk:
                        f.write(blk)
                        pbar.update(len(blk))
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    # Build chunk ranges
    ranges: list[tuple[int, int]] = []
    for start in range(0, total_size, chunk_size):
        end = min(start + chunk_size - 1, total_size - 1)
        ranges.append((start, end))

    # Pre-allocate file on disk
    with open(tmp_path, "wb") as f:
        f.truncate(total_size)

    print(
        f"[download] Parallel download ({num_workers} streams): {dest.name} "
        f"({total_size / 1e6:.1f} MB)"
    )

    def fetch_range(start: int, end: int) -> tuple[int, bytes]:
        for attempt in range(5):
            try:
                r = requests.get(
                    final_url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=60,
                )
                r.raise_for_status()
                return start, r.content
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Unreachable")

    t0 = time.time()
    with open(tmp_path, "r+b") as f, tqdm(
        total=total_size, unit="B", unit_scale=True, desc=dest.name
    ) as pbar:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(fetch_range, s, e) for s, e in ranges]
            for fut in as_completed(futures):
                start, data = fut.result()
                f.seek(start)
                f.write(data)
                pbar.update(len(data))

    tmp_path.replace(dest)
    dt = max(time.time() - t0, 1e-3)
    print(
        f"[download] Finished {dest.name} in {dt:.1f}s "
        f"({(total_size / 1e6) / dt:.2f} MB/s)"
    )
    return dest


def selective_extract_remote_zip(
    url: str,
    dest_dir: Path,
    member_filter: Callable[[str], bool],
    desc: str,
    num_workers: int = 8,
    batch_mb: float = 8.0,
) -> dict[str, int]:
    """Selectively download & extract ONLY matching entries from a remote ZIP via HTTP Range!

    Groups adjacent ZIP entries into contiguous byte-range spans (~8 MB each) so downloading
    thousands of small WFDB files takes only ~50 HTTP Range requests instead of 50,000!
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Resolve redirect once
    head = requests.head(url, allow_redirects=True, timeout=30)
    head.raise_for_status()
    final_url = head.url

    print(f"[remotezip] Reading central directory for {desc}...")
    with RemoteZip(final_url, initial_buffer_size=14 * 1024 * 1024) as rz:
        infos = [info for info in rz.infolist() if not info.is_dir() and member_filter(info.filename)]

    # Skip files already present with matching uncompressed size
    todo: list[zipfile.ZipInfo] = []
    skipped = 0
    for info in infos:
        out_path = dest_dir / info.filename
        if out_path.exists() and out_path.stat().st_size == info.file_size:
            skipped += 1
        else:
            todo.append(info)

    if not todo:
        print(f"[remotezip] {desc}: all {len(infos)} files already extracted!")
        return {"total": len(infos), "extracted": 0, "skipped": skipped}

    # Sort by header_offset so we can coalesce contiguous entries into large HTTP Range batches!
    todo.sort(key=lambda i: i.header_offset)
    max_batch_bytes = int(batch_mb * 1024 * 1024)
    # Also allow small gaps (<= 256 KB) inside a batch to avoid excessive tiny requests
    max_gap_bytes = 256 * 1024

    # Estimate end offset for each entry: local header (30 + len(name) + extra ~ 128B) + compress_size
    # Using exact next header_offset or generous upper margin (1024 bytes) for the last entry in a batch
    batches: list[list[zipfile.ZipInfo]] = []
    cur_batch: list[zipfile.ZipInfo] = []
    cur_start = 0
    cur_end = 0
    for info in todo:
        est_start = info.header_offset
        est_end = info.header_offset + 30 + len(info.filename.encode("utf-8")) + 1024 + info.compress_size
        if not cur_batch:
            cur_batch = [info]
            cur_start = est_start
            cur_end = est_end
        elif (est_start - cur_end) <= max_gap_bytes and (est_end - cur_start) <= max_batch_bytes:
            cur_batch.append(info)
            cur_end = max(cur_end, est_end)
        else:
            batches.append(cur_batch)
            cur_batch = [info]
            cur_start = est_start
            cur_end = est_end
    if cur_batch:
        batches.append(cur_batch)

    total_comp = sum(i.compress_size for i in todo)
    print(
        f"[remotezip] {desc}: extracting {len(todo)} files ({total_comp / 1e6:.1f} MB compressed) "
        f"in {len(batches)} coalesced Range batches ({skipped} already present)..."
    )

    import struct
    import zlib

    def process_batch(batch: list[zipfile.ZipInfo]) -> tuple[int, int]:
        start_off = batch[0].header_offset
        last = batch[-1]
        # Generous tail padding for local extra field + data descriptor
        end_off = last.header_offset + 30 + len(last.filename.encode("utf-8")) + 4096 + last.compress_size

        raw = b""
        for attempt in range(5):
            try:
                resp = requests.get(
                    final_url,
                    headers={"Range": f"bytes={start_off}-{end_off}"},
                    timeout=90,
                )
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                raw = resp.content
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

        extracted_cnt = 0
        bytes_cnt = 0
        for info in batch:
            rel = info.header_offset - start_off
            # Parse ZIP local file header (PK\x03\x04)
            sig, _, _, comp_method, _, _, _, _, _, fname_len, extra_len = struct.unpack_from(
                "<IHHHHHIIIHH", raw, rel
            )
            if sig != 0x04034B50:
                raise RuntimeError(f"Bad local header signature at {info.header_offset} for {info.filename}")
            data_start = rel + 30 + fname_len + extra_len
            comp_data = raw[data_start : data_start + info.compress_size]
            if comp_method == zipfile.ZIP_STORED:
                payload = comp_data
            elif comp_method == zipfile.ZIP_DEFLATED:
                payload = zlib.decompress(comp_data, -zlib.MAX_WBITS)
            else:
                raise RuntimeError(f"Unsupported ZIP compression method {comp_method}")

            out_path = dest_dir / info.filename
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as f:
                f.write(payload)
            extracted_cnt += 1
            bytes_cnt += info.compress_size
        return extracted_cnt, bytes_cnt

    t0 = time.time()
    extracted_total = 0
    with tqdm(total=total_comp, unit="B", unit_scale=True, desc=desc) as pbar:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(process_batch, b) for b in batches]
            for fut in as_completed(futures):
                cnt, nbytes = fut.result()
                extracted_total += cnt
                pbar.update(nbytes)

    dt = max(time.time() - t0, 1e-3)
    print(
        f"[remotezip] {desc}: extracted {extracted_total} files in {dt:.1f}s "
        f"({(total_comp / 1e6) / dt:.2f} MB/s)"
    )
    return {"total": len(infos), "extracted": extracted_total, "skipped": skipped}


def download_ptbxl(dest_root: Path = RAW_DATA_DIR, num_workers: int = 8) -> Path:
    """Download PTB-XL v1.0.3 (all 21,837 100 Hz recordings + metadata CSVs)."""
    target = dest_root / "ptb-xl"
    url = PHYSIONET_URLS["ptb_xl"]

    def keep(name: str) -> bool:
        # Keep metadata CSVs and ALL 21,837 100 Hz recordings (skip redundant 500 Hz to save 1.5 GB!)
        low = name.lower()
        if "/records500/" in low:
            return False
        return (
            low.endswith(".csv")
            or low.endswith(".txt")
            or "/records100/" in low
        )

    selective_extract_remote_zip(
        url=url,
        dest_dir=target,
        member_filter=keep,
        desc="PTB-XL 1.0.3 (Germany, 21,837 ECGs @ 100Hz)",
        num_workers=num_workers,
    )
    return target


def download_challenge_external_cohorts(
    dest_root: Path = RAW_DATA_DIR,
    include_cpsc_extra: bool = True,
    num_workers: int = 8,
) -> Path:
    """Download CPSC 2018 (China), CPSC-Extra (China), and Georgia G12EC (USA) from PhysioNet Challenge 2020."""
    target = dest_root / "challenge-2020"
    url = PHYSIONET_URLS["challenge_2020"]

    allowed_subtrees = ["/training/cpsc_2018/", "/training/georgia/"]
    if include_cpsc_extra:
        allowed_subtrees.append("/training/cpsc_2018_extra/")

    def keep(name: str) -> bool:
        low = name.lower()
        return any(sub in low for sub in allowed_subtrees) and (
            low.endswith(".hea") or low.endswith(".mat")
        )

    selective_extract_remote_zip(
        url=url,
        dest_dir=target,
        member_filter=keep,
        desc="CPSC 2018 + Extra (China) & Georgia G12EC (USA)",
        num_workers=num_workers,
    )
    return target


def download_chapman_shaoxing(
    dest_root: Path = RAW_DATA_DIR,
    chapman_only: bool = False,
    num_workers: int = 8,
) -> Path:
    """Download Chapman-Shaoxing & Ningbo (China, up to 45,152 ECGs) from PhysioNet ECG-Arrhythmia 1.0.0."""
    target = dest_root / "ecg-arrhythmia"
    url = PHYSIONET_URLS["ecg_arrhythmia"]

    def keep(name: str) -> bool:
        low = name.lower()
        if low.endswith(".csv") or low.endswith("records"):
            return True
        if not (low.endswith(".hea") or low.endswith(".mat")):
            return False
        if chapman_only:
            # Folders 01-11 contain JS00001..JS10646 (Chapman-Shaoxing proper, ~10,600 ECGs)
            parts = name.replace("\\", "/").split("/")
            for p in parts:
                if p.isdigit() and len(p) == 2:
                    return int(p) <= 11
            return False
        return True

    label = (
        "Chapman-Shaoxing (China, ~10.6k ECGs)"
        if chapman_only
        else "Chapman-Shaoxing & Ningbo (China, 45,152 ECGs)"
    )
    selective_extract_remote_zip(
        url=url,
        dest_dir=target,
        member_filter=keep,
        desc=label,
        num_workers=num_workers,
    )
    return target

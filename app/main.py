"""Vercel-ready FastAPI entrypoint for CardioGuard 12-Lead Clinical ECG Workstation.

Uses the lean ONNX Runtime engine (zero PyTorch/pandas/sklearn required at runtime)
so Vercel Fluid Compute builds quickly (<110 MB bundle) with <1s cold starts.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np

# Ensure src/ is on sys.path on serverless runtimes where editable installs aren't used
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cardioguard.cloud_inference import (  # noqa: E402
    CloudCardioGuardEngine,
    canonicalize_12lead_pure,
    parse_csv_bytes_to_12lead,
    parse_wfdb_hea_mat_files,
)
from cardioguard.config import (  # noqa: E402
    CANONICAL_LEADS,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    COHORT_INFO,
    FIGURES_DIR,
    SAMPLING_RATE,
)

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="CardioGuard AI — Cross-Country Phase-Invariant ECG Screening",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: CloudCardioGuardEngine | None = None


def get_engine() -> CloudCardioGuardEngine:
    global _engine
    if _engine is None:
        _engine = CloudCardioGuardEngine()
    return _engine


@app.get("/api/health")
def health() -> dict[str, Any]:
    eng = get_engine()
    return {
        "status": "ok",
        "runtime": "onnxruntime",
        "available_cohorts": eng.available_cohorts,
        "classes": list(CLASS_NAMES),
        "leads": list(CANONICAL_LEADS),
        "sampling_rate": SAMPLING_RATE,
    }


@app.get("/api/cohorts")
def list_cohorts() -> dict[str, Any]:
    eng = get_engine()
    items = []
    for c in eng.available_cohorts:
        info = COHORT_INFO.get(c, {"name": c, "country": "External", "institution": c, "role": "External Test"})
        items.append({"id": c, **info})
    return {
        "cohorts": items,
        "probes": [
            {
                "id": k,
                "label": v.display_name,
                "category": v.category,
                "peak_group_delay_ms": v.peak_group_delay_ms,
                "unitary_magnitude": v.unitary_magnitude,
                "description": v.description,
            }
            for k, v in eng.filter_suite.specs.items()
        ],
        "classes": [{"code": c, "name": CLASS_DESCRIPTIONS[c]} for c in CLASS_NAMES],
    }


@app.get("/api/cases")
def list_cases(
    cohort: str = Query("ptbxl_test"),
    pathology: str = Query("ALL"),
    limit: int = Query(48, ge=1, le=60),
) -> dict[str, Any]:
    eng = get_engine()
    if cohort not in eng.available_cohorts:
        raise HTTPException(status_code=404, detail=f"Cohort '{cohort}' not available")
    return {"cohort": cohort, "cases": eng.list_curated_cases(cohort, pathology, limit)}


@app.get("/api/screen")
def screen_record(
    cohort: str = Query("ptbxl_test"),
    index: int = Query(0, ge=0),
    filter_probe: str = Query("clean"),
    custom_gd_ms: float | None = Query(None, ge=0.0, le=180.0),
    explain_class: str | None = Query(None),
) -> dict[str, Any]:
    eng = get_engine()
    try:
        return eng.screen_cohort_record(
            cohort=cohort,
            index=index,
            filter_probe=filter_probe,
            custom_gd_ms=custom_gd_ms,
            explain_class=explain_class,
        )
    except (KeyError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/upload")
async def upload_and_screen(
    files: list[UploadFile] = File(...),
    sampling_rate: float = Form(100.0),
    filter_probe: str = Form("clean"),
    custom_gd_ms: float | None = Form(None),
    explain_class: str | None = Form(None),
) -> dict[str, Any]:
    """Screen a user-uploaded real 12-lead ECG (.csv, .npy, or WFDB .hea + .mat pair)."""
    eng = get_engine()
    if not files:
        raise HTTPException(status_code=400, detail="Upload a 12-lead ECG file (.csv, .npy, or WFDB .hea + .mat).")

    names = [f.filename or "upload" for f in files]
    suffixes = {Path(n).suffix.lower() for n in names}
    x_mv: np.ndarray | None = None
    src_label = ", ".join(names)

    try:
        if ".hea" in suffixes:
            hea_bytes: bytes | None = None
            mat_bytes: bytes | None = None
            for uf in files:
                suf = Path(uf.filename or "").suffix.lower()
                if suf == ".hea":
                    hea_bytes = await uf.read()
                elif suf == ".mat":
                    mat_bytes = await uf.read()
            if hea_bytes is None or mat_bytes is None:
                raise HTTPException(
                    status_code=400,
                    detail="WFDB cloud upload requires both `.hea` header and `.mat` signal files together.",
                )
            x_mv, meta = parse_wfdb_hea_mat_files(hea_bytes, mat_bytes)
            src_label = f"WFDB Upload ({meta.get('record_id', 'rec')}, {meta.get('fs', sampling_rate)} Hz)"
        elif ".npy" in suffixes:
            raw = await files[0].read()
            arr = np.load(io.BytesIO(raw)).astype(np.float32)
            if arr.ndim != 2:
                raise HTTPException(status_code=400, detail=f"Expected 2D array (12, T) or (T, 12), got {arr.shape}")
            if arr.shape[0] != 12 and arr.shape[1] == 12:
                arr = arr.T
            if arr.shape[0] != 12:
                raise HTTPException(status_code=400, detail=f"Expected 12 leads, got shape {arr.shape}")
            x_mv = canonicalize_12lead_pure(arr, list(CANONICAL_LEADS), orig_fs=float(sampling_rate))
        elif ".csv" in suffixes or ".txt" in suffixes:
            raw = await files[0].read()
            x_mv = parse_csv_bytes_to_12lead(raw, sampling_rate=float(sampling_rate))
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported format. Upload .csv, .npy, or paired WFDB .hea + .mat files.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse ECG upload: {exc}") from exc

    if x_mv is None:
        raise HTTPException(status_code=400, detail="Signal could not be canonicalized (too short, flat, or missing leads).")

    return eng.screen_signal(
        ecg_mv=x_mv,
        filter_probe=filter_probe,
        custom_gd_ms=custom_gd_ms,
        explain_class=explain_class,
        ground_truth=None,
        metadata={
            "cohort": "uploaded",
            "cohort_name": "Uploaded Clinical ECG",
            "country": "User Upload",
            "institution": src_label,
            "record_id": Path(names[0]).stem,
            "age": None,
            "sex": "Unknown",
            "device": "External Upload",
        },
    )


@app.get("/api/benchmark")
def get_benchmark() -> dict[str, Any]:
    eng = get_engine()
    return eng.get_benchmark_results()


@app.get("/api/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    path = FIGURES_DIR / safe_name
    if not path.exists() or path.suffix.lower() != ".png":
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(path, media_type="image/png")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")

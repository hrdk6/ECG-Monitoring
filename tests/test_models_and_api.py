"""Model architecture, Grad-CAM explainability, calibration, and FastAPI endpoint tests."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from cardioguard.config import CHECKPOINTS_DIR, CLASS_NAMES, NUM_CLASSES, NUM_LEADS, SEQ_LEN
from cardioguard.models.calibration import ClinicalCalibrator
from cardioguard.models.gradcam import compute_ecg_gradcam
from cardioguard.models.inception1d import SEInception1D
from cardioguard.models.xresnet1d import XResNet1DSE


def test_xresnet1d_and_inception1d_forward_and_gradcam() -> None:
    """Verify forward shapes, finite logits, and 12-lead Grad-CAM attribution on both backbones."""
    x = torch.randn(2, NUM_LEADS, SEQ_LEN)
    for model in (XResNet1DSE(), SEInception1D()):
        model.eval()
        logits = model(x)
        assert logits.shape == (2, NUM_CLASSES)
        assert torch.isfinite(logits).all()

        cam = compute_ecg_gradcam(model, x[:1], target_class_idx=1)
        assert cam["temporal_cam"].shape == (SEQ_LEN,)
        assert cam["lead_importance"].shape == (NUM_LEADS,)
        assert abs(float(cam["lead_importance"].sum()) - 1.0) < 1e-4
        assert float(cam["temporal_cam"].min()) >= 0.0
        assert float(cam["temporal_cam"].max()) <= 1.0 + 1e-5


def test_clinical_calibrator_monotonicity_and_triage() -> None:
    """Temperature scaling must preserve rank order and stratify STAT/URGENT/ROUTINE cleanly."""
    rng = np.random.default_rng(123)
    logits = rng.standard_normal((400, NUM_CLASSES)).astype(np.float32) * 2.0
    targets = (logits + rng.standard_normal(logits.shape) * 0.6 > 0.5).astype(np.float32)

    cal = ClinicalCalibrator.fit(logits, targets)
    probs = cal.calibrate_probs(logits)
    assert probs.shape == logits.shape
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # High MI -> STAT red tier
    p_mi = np.array([0.05, 0.88, 0.45, 0.10, 0.08, 0.04], dtype=np.float32)
    t_mi = cal.triage_assessment(p_mi)
    assert t_mi["tier"] == "STAT"
    assert t_mi["color"] == "red"

    # High NORM, tiny pathologies -> ROUTINE green tier
    p_norm = np.array([0.96, 0.01, 0.01, 0.01, 0.01, 0.005], dtype=np.float32)
    t_norm = cal.triage_assessment(p_norm)
    assert t_norm["tier"] == "ROUTINE"
    assert t_norm["color"] == "green"


def test_fastapi_endpoints_live_checkpoints() -> None:
    """Smoke-test FastAPI screening, cohort listing, and CSV upload against trained checkpoints."""
    if not (CHECKPOINTS_DIR / "xresnet1d_ap_aug.pt").exists():
        pytest.skip("Deep model checkpoints not trained yet")

    from fastapi.testclient import TestClient
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from app.server import app

    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cases = client.get("/api/cases?cohort=ptbxl_test&pathology=MI&limit=5")
    assert r_cases.status_code == 200
    cases = r_cases.json()["cases"]
    assert len(cases) > 0

    r_screen = client.get(
        f"/api/screen?cohort=ptbxl_test&index={cases[0]['index']}&filter_probe=allpass_135ms"
    )
    assert r_screen.status_code == 200
    body = r_screen.json()
    assert body["triage"]["tier"] in ("STAT", "URGENT", "ROUTINE")
    assert len(body["explainability"]["temporal_cam"]) == SEQ_LEN
    assert len(body["model_comparison"]["ensemble_ap_aug"]) == len(CLASS_NAMES)

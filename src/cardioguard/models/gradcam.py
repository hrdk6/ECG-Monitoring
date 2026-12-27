"""1D Temporal Grad-CAM + 12-Lead Clinical Attribution for ECG Explainability.

Produces two complementary, clinician-interpretable explanations for any target pathology:
  1. `temporal_cam`: Smooth [0, 1] salience curve over all 1,000 time samples (10.0 s)
     highlighting the exact beats / QRS complexes / ST segments driving the alert.
  2. `lead_importance`: Normalized importance across all 12 standard leads (`I..V6`) via
     Smooth Input-Gradient energy so clinicians see anatomical territory (e.g., V1-V4 for
     anterior MI, II/III/aVF for inferior MI, V1/V6 for bundle branch blocks).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from cardioguard.config import CANONICAL_LEADS


def compute_ecg_gradcam(
    model: nn.Module,
    x_standardized: torch.Tensor,
    target_class_idx: int,
) -> dict[str, np.ndarray]:
    """Compute temporal 1D Grad-CAM and 12-lead anatomical importance for a single (1, 12, T) ECG."""
    was_training = model.training
    model.eval()

    x = x_standardized.detach().clone().requires_grad_(True)
    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.get_cam_target_layer()

    def fwd_hook(_mod: nn.Module, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        activations.append(out)

    def bwd_hook(_mod: nn.Module, _grad_in: tuple[torch.Tensor, ...], grad_out: tuple[torch.Tensor, ...]) -> None:
        gradients.append(grad_out[0])

    h_f = target_layer.register_forward_hook(fwd_hook)
    h_b = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad(set_to_none=True)
        logits = model(x)  # (1, num_classes)
        score = logits[0, target_class_idx]
        score.backward()

        act = activations[0]  # (1, C, T')
        grad = gradients[0]  # (1, C, T')

        # Standard Grad-CAM weighting
        weights = grad.mean(dim=-1, keepdim=True)  # (1, C, 1)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, T')
        cam_up = F.interpolate(cam, size=x.shape[-1], mode="linear", align_corners=False)
        cam_np = cam_up[0, 0].detach().cpu().numpy().astype(np.float32)
        c_max = float(cam_np.max())
        if c_max > 1e-8:
            cam_np = cam_np / c_max

        # 12-lead anatomical attribution via |grad * input| aggregated per lead
        inp_grad = (x.grad * x).abs()[0].detach().cpu().numpy()  # (12, T)
        lead_raw = inp_grad.mean(axis=-1)  # (12,)
        lead_norm = lead_raw / (float(lead_raw.sum()) + 1e-8)

        # Lead-specific 2D saliency map (12, T) combining temporal Grad-CAM & lead weight
        lead_time = cam_np[None, :] * (lead_norm[:, None] / (float(lead_norm.max()) + 1e-8))

        return {
            "temporal_cam": cam_np,  # (1000,) in [0, 1]
            "lead_importance": lead_norm.astype(np.float32),  # (12,) sums to 1
            "lead_names": np.array(CANONICAL_LEADS),
            "lead_time_saliency": lead_time.astype(np.float32),  # (12, 1000) in [0, 1]
        }
    finally:
        h_f.remove()
        h_b.remove()
        model.zero_grad(set_to_none=True)
        if was_training:
            model.train()

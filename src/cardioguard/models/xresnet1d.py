"""XResNet1D-SE: Multi-Scale Squeeze-and-Excitation 1D Residual Network for 12-Lead ECGs.

Combines:
  - Multi-scale parallel stem (kernels 3, 7, 15 = 30ms, 70ms, 150ms at 100 Hz)
  - 4 Residual stages with Squeeze-and-Excitation channel attention and anti-aliased AvgPool skips
  - Hybrid GlobalAvg + GlobalMax + Gated Temporal Attention pooling
  - Exposed target convolutional feature map (`get_cam_target_layer`) for 1D Grad-CAM
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cardioguard.config import NUM_CLASSES, NUM_LEADS


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel recalibration for 1D physiological signals."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.fc1 = nn.Conv1d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv1d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1, keepdim=True)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResBlock1DSE(nn.Module):
    """Pre-refined residual 1D block with anti-aliased AvgPool downsampling and SE attention."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 7,
        stride: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)

        if stride != 1 or in_ch != out_ch:
            layers: list[nn.Module] = []
            if stride != 1:
                layers.append(nn.AvgPool1d(kernel_size=stride, stride=stride, ceil_mode=True))
            if in_ch != out_ch:
                layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False))
                layers.append(nn.BatchNorm1d(out_ch))
            self.shortcut = nn.Sequential(*layers)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        shortcut = self.shortcut(x)
        # Handle occasional odd length mismatch by trimming 1 sample if ceil_mode padded
        if shortcut.shape[-1] != out.shape[-1]:
            min_t = min(shortcut.shape[-1], out.shape[-1])
            shortcut = shortcut[..., :min_t]
            out = out[..., :min_t]
        return self.act(out + shortcut)


class TemporalAttentionPool1D(nn.Module):
    """Gated temporal attention pooling highlighting clinically salient beats/segments."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 4, 32)
        self.attn_v = nn.Conv1d(channels, hidden, kernel_size=1)
        self.attn_u = nn.Conv1d(channels, hidden, kernel_size=1)
        self.attn_w = nn.Conv1d(hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, T)
        h = torch.tanh(self.attn_v(x)) * torch.sigmoid(self.attn_u(x))
        logits = self.attn_w(h)  # (B, 1, T)
        weights = torch.softmax(logits, dim=-1)
        pooled = torch.sum(x * weights, dim=-1)  # (B, C)
        return pooled, weights.squeeze(1)


class XResNet1DSE(nn.Module):
    """Multi-scale SE-XResNet1D clinical 12-lead ECG classifier."""

    def __init__(
        self,
        in_leads: int = NUM_LEADS,
        num_classes: int = NUM_CLASSES,
        base_channels: int = 64,
        blocks_per_stage: tuple[int, int, int, int] = (2, 2, 3, 2),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_leads = in_leads
        self.num_classes = num_classes

        # Multi-scale stem capturing narrow QRS spikes (30ms) & broader P/T complexes (150ms)
        branch_ch = base_channels // 2
        self.stem_k3 = nn.Conv1d(in_leads, branch_ch, kernel_size=3, padding=1, bias=False)
        self.stem_k7 = nn.Conv1d(in_leads, branch_ch, kernel_size=7, padding=3, bias=False)
        self.stem_k15 = nn.Conv1d(in_leads, branch_ch, kernel_size=15, padding=7, bias=False)
        self.stem_bn = nn.BatchNorm1d(branch_ch * 3)
        self.stem_proj = nn.Sequential(
            nn.Conv1d(branch_ch * 3, base_channels, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.SiLU(inplace=True),
        )

        # 4 residual stages (temporal stride: 2 -> 4 -> 8 -> 16 -> 32 => ~32 temporal bins over 10s)
        c = base_channels
        self.stage1 = self._make_stage(c, c, blocks_per_stage[0], kernel_size=7, stride=1, dropout=0.10)
        self.stage2 = self._make_stage(c, c * 2, blocks_per_stage[1], kernel_size=7, stride=2, dropout=0.10)
        self.stage3 = self._make_stage(c * 2, c * 4, blocks_per_stage[2], kernel_size=5, stride=2, dropout=0.15)
        self.stage4 = self._make_stage(c * 4, c * 6, blocks_per_stage[3], kernel_size=5, stride=2, dropout=0.15)

        final_ch = c * 6
        self.attn_pool = TemporalAttentionPool1D(final_ch)
        self.head = nn.Sequential(
            nn.LayerNorm(final_ch * 3),
            nn.Dropout(dropout),
            nn.Linear(final_ch * 3, final_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(final_ch, num_classes),
        )
        self._init_weights()

    @staticmethod
    def _make_stage(
        in_ch: int,
        out_ch: int,
        n_blocks: int,
        kernel_size: int,
        stride: int,
        dropout: float,
    ) -> nn.Sequential:
        blocks = [ResBlock1DSE(in_ch, out_ch, kernel_size=kernel_size, stride=stride, dropout=dropout)]
        for _ in range(1, n_blocks):
            blocks.append(ResBlock1DSE(out_ch, out_ch, kernel_size=kernel_size, stride=1, dropout=dropout))
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_cam_target_layer(self) -> nn.Module:
        """Return last high-resolution convolutional stage for 1D Grad-CAM."""
        return self.stage4

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.stem_k3(x), self.stem_k7(x), self.stem_k15(x)], dim=1)
        h = F.silu(self.stem_bn(h), inplace=True)
        h = self.stem_proj(h)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)  # (B, C, T')
        avg_p = feats.mean(dim=-1)
        max_p = feats.amax(dim=-1)
        att_p, _ = self.attn_pool(feats)
        pooled = torch.cat([avg_p, max_p, att_p], dim=1)
        return self.head(pooled)

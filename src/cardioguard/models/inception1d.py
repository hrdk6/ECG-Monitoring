"""SE-InceptionTime-1D: Multi-Scale Parallel-Kernel 1D Architecture for 12-Lead ECGs.

Uses parallel convolutional kernels (k = 5, 11, 21, 41 = 50ms..410ms at 100 Hz) inside each
Inception module so narrow QRS abnormalities (CD), ST-segment elevations (MI/STTC), and
inter-beat rhythm spacing (AFIB) are captured concurrently at multiple temporal scales.
Architecturally complementary to XResNet1D-SE for high-diversity clinical ensembling.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cardioguard.config import NUM_CLASSES, NUM_LEADS
from cardioguard.models.xresnet1d import SEBlock1D, TemporalAttentionPool1D


class InceptionModule1D(nn.Module):
    """Single 1D Inception module with bottleneck, 4 multi-scale kernels, MaxPool branch, and SE."""

    def __init__(
        self,
        in_ch: int,
        nb_filters: int = 40,
        bottleneck_ch: int = 40,
        kernel_sizes: tuple[int, ...] = (5, 11, 21, 41),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.bottleneck = (
            nn.Conv1d(in_ch, bottleneck_ch, kernel_size=1, bias=False)
            if in_ch > 1
            else nn.Identity()
        )
        b_in = bottleneck_ch if in_ch > 1 else in_ch
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(b_in, nb_filters, kernel_size=k, padding=k // 2, bias=False)
                for k in kernel_sizes
            ]
        )
        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_ch, nb_filters, kernel_size=1, bias=False),
        )
        out_ch = nb_filters * (len(kernel_sizes) + 1)
        self.out_ch = out_ch
        self.bn = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = self.bottleneck(x)
        outs = [branch(xb) for branch in self.branches]
        outs.append(self.pool_branch(x))
        h = torch.cat(outs, dim=1)
        h = F.silu(self.bn(h), inplace=True)
        h = self.se(h)
        return self.drop(h)


class SEInception1D(nn.Module):
    """6-Block Residual SE-InceptionTime-1D for 12-lead ECG screening."""

    def __init__(
        self,
        in_leads: int = NUM_LEADS,
        num_classes: int = NUM_CLASSES,
        nb_filters: int = 40,
        bottleneck_ch: int = 40,
        kernel_sizes: tuple[int, ...] = (5, 11, 21, 41),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        out_ch = nb_filters * (len(kernel_sizes) + 1)  # 40 * 5 = 200 channels

        # Mild temporal stem (stride 2 -> 500 samples for fast multi-scale convolutions)
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.SiLU(inplace=True),
        )

        # Residual Stage 1 (3 Inception blocks at 50 Hz effective rate)
        self.inc1 = InceptionModule1D(64, nb_filters, bottleneck_ch, kernel_sizes, dropout=0.10)
        self.inc2 = InceptionModule1D(out_ch, nb_filters, bottleneck_ch, kernel_sizes, dropout=0.10)
        self.inc3 = InceptionModule1D(out_ch, nb_filters, bottleneck_ch, kernel_sizes, dropout=0.10)
        self.skip1 = nn.Sequential(
            nn.Conv1d(64, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )

        self.down = nn.AvgPool1d(kernel_size=2, stride=2)

        # Residual Stage 2 (3 Inception blocks at 25 Hz effective rate -> receptive field > 1.6s per layer!)
        self.inc4 = InceptionModule1D(out_ch, nb_filters, bottleneck_ch, kernel_sizes, dropout=0.15)
        self.inc5 = InceptionModule1D(out_ch, nb_filters, bottleneck_ch, kernel_sizes, dropout=0.15)
        self.inc6 = InceptionModule1D(out_ch, nb_filters, bottleneck_ch, kernel_sizes, dropout=0.15)
        self.skip2 = nn.Sequential(
            nn.Conv1d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_ch),
        )

        self.attn_pool = TemporalAttentionPool1D(out_ch)
        self.head = nn.Sequential(
            nn.LayerNorm(out_ch * 3),
            nn.Dropout(dropout),
            nn.Linear(out_ch * 3, out_ch),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(out_ch, num_classes),
        )

    def get_cam_target_layer(self) -> nn.Module:
        return self.inc6

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.stem(x)
        h = self.inc3(self.inc2(self.inc1(h0)))
        h = F.silu(h + self.skip1(h0), inplace=True)
        h1 = self.down(h)
        h2 = self.inc6(self.inc5(self.inc4(h1)))
        h_out = F.silu(h2 + self.skip2(h1), inplace=True)
        return h_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        avg_p = feats.mean(dim=-1)
        max_p = feats.amax(dim=-1)
        att_p, _ = self.attn_pool(feats)
        pooled = torch.cat([avg_p, max_p, att_p], dim=1)
        return self.head(pooled)

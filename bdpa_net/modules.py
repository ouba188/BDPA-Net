"""Core architectural building blocks for BDPA-Net (100% self-contained PyTorch).

《面向跨港口 SAR 舰船识别的空频先验感知双向解耦与原型对齐网络》
Spatial-Frequency Prior-Aware Bidirectional Disentanglement and Prototype Alignment Network (BDPA-Net).
"""
import math
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F
from torchvision.models import convnext_tiny


def weighted_pool(features: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Spatially weighted average pooling supporting [B, C, H, W] or [B, P, C, H, W]."""
    w = weights.to(features.dtype)
    if features.ndim == 4:
        # features: [B, C, H, W], weights: [B, H, W]
        num = (features * w.unsqueeze(1)).sum(dim=(-2, -1))
        den = w.sum(dim=(-2, -1), keepdim=False).clamp_min(1e-6).unsqueeze(1)
        return num / den
    if features.ndim == 5:
        # features: [B, P, C, H, W], weights: [B, P, H, W]
        num = (features * w.unsqueeze(2)).sum(dim=(-2, -1))
        den = w.sum(dim=(-2, -1), keepdim=False).clamp_min(1e-6).unsqueeze(2)
        return num / den
    raise ValueError(f"Unsupported feature ndim={features.ndim}")


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambd: float):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


def build_convnext_sar_backbone(weights_path: Optional[str] = None, stochastic_depth: float = 0.1) -> nn.ModuleList:
    """Single-polarization 3-scale ConvNeXt-Tiny backbone (strides 4, 8, 16 -> channels 96, 192, 384)."""
    net = convnext_tiny(weights=None, stochastic_depth_prob=stochastic_depth)
    if weights_path is not None and Path(weights_path).exists():
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        net.load_state_dict(state, strict=False)
    # Adapt 3-channel RGB stem to 1-channel SAR polarization via mean initialization
    old_conv = net.features[0][0]
    new_conv = nn.Conv2d(1, old_conv.out_channels, kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride, padding=old_conv.padding, bias=(old_conv.bias is not None))
    with torch.no_grad():
        new_conv.weight.copy_(old_conv.weight.mean(dim=1, keepdim=True))
        if old_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    net.features[0][0] = new_conv
    # Return first 6 blocks: (stem, stage1, down1, stage2, down2, stage3)
    return nn.ModuleList(list(net.features[:6]))


class EarlyHFDM(nn.Module):
    """Shallow Bottom-Up Hierarchical Feature Decoupling Module (HFDM).

    Separates 96-ch stride-4 SAR features into Detail (3x3 grouped dynamic softmax filter)
    and Structure (5x5 dynamic softmax filter) subspaces with bounded Detail->Structure
    reweighting, suppressing multiplicative SAR speckle before deep semantic encoding.
    """

    def __init__(self, channels: int = 96, num_groups: int = 4):
        super().__init__()
        half = channels // 2
        self.half = half
        self.num_groups = num_groups
        assert half % num_groups == 0

        self.in_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.in_norm = nn.GroupNorm(8, channels)

        self.detail_kernel = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
            nn.GELU(),
            nn.Conv2d(half, num_groups * 9, kernel_size=1),
        )
        self.struct_kernel = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=5, padding=2, groups=half, bias=False),
            nn.GELU(),
            nn.Conv2d(half, 25, kernel_size=1),
        )
        self.detail_guide = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
            nn.Conv2d(half, half, kernel_size=1),
        )
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.res_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    @staticmethod
    def _dynamic_filter(feat: torch.Tensor, weight_logits: torch.Tensor, k: int, groups: int) -> torch.Tensor:
        b, c, h, w = feat.shape
        w_norm = weight_logits.view(b, groups, k * k, h * w).softmax(dim=2)
        patches = F.unfold(feat, kernel_size=k, padding=k // 2)
        patches = patches.view(b, groups, c // groups, k * k, h * w)
        return (patches * w_norm[:, :, None, :, :]).sum(dim=3).view(b, c, h, w)

    def forward(self, x: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.in_norm(self.in_proj(x * support)))
        m_d, m_s = h.split(self.half, dim=1)
        n_d = self._dynamic_filter(m_d, self.detail_kernel(m_d), k=3, groups=self.num_groups)
        n_s = self._dynamic_filter(m_s, self.struct_kernel(m_s), k=5, groups=1)
        n_s = n_s * (1.0 + torch.tanh(self.detail_guide(n_d)))
        merged = self.out_proj(torch.cat([n_d, n_s], dim=1))
        return (x + self.res_scale * merged) * support


class SpatialFreqDSDM(nn.Module):
    """Spatial-Frequency Dynamic Filtering Module (SFDF, 空频动态滤波模块 — Pure-Residual Zero-Attenuation).

    Adapted for SAR coherent speckle physics without attenuating weak-scattering small ships:
      1. Preserves the full 3x3 detail & 5x5 structure dynamic filtering main path.
      2. Extracts the 169-param domain-invariant Spatial-Frequency Prior Map W_s combining
         smoothed Laplacian + DoA (Avg3 - Avg7) to suppress single-pixel speckle & low-freq DC shift.
      3. Applies zero-init pure residual modulation:
         n_d = n_d * (1 + alpha_d * (W_s - 0.5)), n_s = n_s * (1 + alpha_s * (0.5 - W_s)).
      4. Returns W_s [B, 1, H, W] so downstream SSEM foreground attention A and GPAM
         Dustbin can leverage explicit spatial-frequency priors.
    """

    def __init__(self, channels: int = 96, num_groups: int = 4):
        super().__init__()
        half = channels // 2
        self.half = half
        self.num_groups = num_groups
        assert half % num_groups == 0

        self.in_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.in_norm = nn.GroupNorm(8, channels)
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("lap_kernel", lap)
        self.sf_proxy_head = nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(2, 8),
            nn.GELU(),
            nn.Conv2d(8, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.alpha_d = nn.Parameter(torch.tensor(0.0))
        self.alpha_s = nn.Parameter(torch.tensor(0.0))
        self.detail_kernel = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
            nn.GELU(),
            nn.Conv2d(half, num_groups * 9, kernel_size=1),
        )
        self.struct_kernel = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=5, padding=2, groups=half, bias=False),
            nn.GELU(),
            nn.Conv2d(half, 25, kernel_size=1),
        )
        self.detail_guide = nn.Sequential(
            nn.Conv2d(half, half, kernel_size=3, padding=1, groups=half, bias=False),
            nn.Conv2d(half, half, kernel_size=1),
        )
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.res_scale = nn.Parameter(torch.full((1, channels, 1, 1), 0.1))

    @staticmethod
    def _dynamic_filter(feat: torch.Tensor, weight_logits: torch.Tensor, k: int, groups: int) -> torch.Tensor:
        b, c, h, w = feat.shape
        w_norm = weight_logits.view(b, groups, k * k, h * w).softmax(dim=2)
        patches = F.unfold(feat, kernel_size=k, padding=k // 2).view(b, groups, c // groups, k * k, h * w)
        return (patches * w_norm[:, :, None, :, :]).sum(dim=3).view(b, c, h, w)

    def forward(self, x: torch.Tensor, support: torch.Tensor):
        h = F.gelu(self.in_norm(self.in_proj(x * support)))
        ch_mean = h.mean(dim=1, keepdim=True)
        lap_smooth = F.avg_pool2d(F.conv2d(ch_mean, self.lap_kernel, padding=1).abs(), 3, 1, 1)
        bandpass_doa = (F.avg_pool2d(ch_mean, 3, 1, 1) - F.avg_pool2d(ch_mean, 7, 1, 3)).abs()
        ws = self.sf_proxy_head(torch.cat([lap_smooth, bandpass_doa], dim=1)) * support

        m_d, m_s = h.split(self.half, dim=1)
        n_d = self._dynamic_filter(m_d, self.detail_kernel(m_d), k=3, groups=self.num_groups)
        n_s = self._dynamic_filter(m_s, self.struct_kernel(m_s), k=5, groups=1)
        n_d = n_d * (1.0 + self.alpha_d * (ws - 0.5))
        n_s = n_s * (1.0 + self.alpha_s * (0.5 - ws))
        n_s = n_s * (1.0 + torch.tanh(self.detail_guide(n_d)))

        merged = self.out_proj(torch.cat([n_d, n_s], dim=1))
        return (x + self.res_scale * merged) * support, ws


# Clean BDPA-Net alias for Spatial-Frequency Dynamic Filtering Module (SFDF)
SFDF = SpatialFreqDSDM


class CICSChannelGate(nn.Module):
    """Cross-Scale Channel Gated Collaboration (CICS-CGC) with identity-centered residual gating."""

    def __init__(self, channels: int = 256, reduction: int = 4):
        super().__init__()
        hid = max(channels // reduction, 32)
        self.mlp = nn.Sequential(
            nn.Linear(channels * 2, hid),
            nn.GELU(),
            nn.Linear(hid, channels),
        )
        self.gamma = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, target_feat: torch.Tensor, context_feat: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
        w = support[:, 0]
        p_t = weighted_pool(target_feat, w)
        p_c = weighted_pool(context_feat, w)
        s_hat = self.mlp(torch.cat([p_t, p_c], dim=1))[..., None, None]
        gate = 1.0 + torch.tanh(self.gamma * s_hat + self.beta)
        return (target_feat * gate) * support


class CenterBiasedForegroundAttention(nn.Module):
    """OBB-free self-learned foreground probability map A in (0, 1) with center-position
    and optional band-pass spatial-frequency (W_s) dual priors.
    """

    def __init__(self, channels: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )
        self.log_sigma = nn.Parameter(torch.tensor(math.log(0.45)))
        self.center_weight = nn.Parameter(torch.tensor(1.5))
        self.sf_weight = nn.Parameter(torch.tensor(0.0))  # zero-init adaptive spatial-frequency prior weight
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -0.5)

    def forward(self, feat: torch.Tensor, support: torch.Tensor, sf_proxy: Optional[torch.Tensor] = None) -> torch.Tensor:
        _, _, h, w = feat.shape
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=feat.dtype),
            torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=feat.dtype),
            indexing="ij",
        )
        sigma = self.log_sigma.exp().clamp(0.15, 2.0)
        prior = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))[None, None, :, :]
        logits = self.net(feat * support) + self.center_weight * (prior - 0.5)
        if sf_proxy is not None:
            ws = F.interpolate(sf_proxy, size=(h, w), mode="bilinear", align_corners=False) if sf_proxy.shape[-2:] != (h, w) else sf_proxy
            logits = logits + self.sf_weight * (ws - 0.5)
        return torch.sigmoid(logits) * support


class OrientedRectSCFM(nn.Module):
    """Differentiable Structure-Constrained Oriented Rectangular Sampling (3x5 SCFM)."""

    def __init__(self, channels: int = 256, kh: int = 3, kw: int = 5):
        super().__init__()
        self.channels = channels
        self.kh, self.kw = kh, kw
        self.n_pts = kh * kw

        self.param_head = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 3),
        )
        nn.init.zeros_(self.param_head[-1].weight)
        nn.init.zeros_(self.param_head[-1].bias)

        ys = torch.linspace(-(kh - 1) / 2.0, (kh - 1) / 2.0, kh)
        xs = torch.linspace(-(kw - 1) / 2.0, (kw - 1) / 2.0, kw)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("base_offsets", torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1))

        self.dw_weight = nn.Parameter(torch.full((channels, self.n_pts), 1.0 / self.n_pts))
        self.pw = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(8, channels)
        self.res_scale = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def _sample_oriented(self, x: torch.Tensor, support: torch.Tensor, raw_p: torch.Tensor):
        b, c, h, w = x.shape
        theta = math.pi * torch.sigmoid(raw_p[:, 0])
        sh = 0.5 + 1.5 * torch.sigmoid(raw_p[:, 1])
        sw = 0.5 + 1.5 * torch.sigmoid(raw_p[:, 2])

        cos_t, sin_t = torch.cos(theta), torch.sin(theta)
        ox = self.base_offsets[:, 0][None, :] * sw[:, None]
        oy = self.base_offsets[:, 1][None, :] * sh[:, None]
        rx = ox * cos_t[:, None] - oy * sin_t[:, None]
        ry = ox * sin_t[:, None] + oy * cos_t[:, None]

        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device, dtype=x.dtype),
            torch.arange(w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        gx = (xx[None, None, :, :] + rx[:, :, None, None]) * (2.0 / max(w - 1, 1)) - 1.0
        gy = (yy[None, None, :, :] + ry[:, :, None, None]) * (2.0 / max(h - 1, 1)) - 1.0
        grid = torch.stack([gx, gy], dim=-1).reshape(b, self.n_pts * h, w, 2)

        sampled = F.grid_sample(x * support, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        sampled = sampled.view(b, c, self.n_pts, h, w)
        agg = (sampled * self.dw_weight[None, :, :, None, None]).sum(dim=2)
        out = self.pw(F.gelu(self.norm(agg)))
        return (x + self.res_scale * out) * support, theta

    def forward(self, x: torch.Tensor, support: torch.Tensor, fg_attn: Optional[torch.Tensor] = None):
        return self._sample_oriented(x, support, self.param_head(x * support))


class AttnGuidedOrientedRectSCFM(OrientedRectSCFM):
    """OrientedRectSCFM whose (theta, s_h, s_w) parameter head is modulated by foreground attention A."""

    def __init__(self, channels: int = 256, kh: int = 3, kw: int = 5, attn_floor: float = 0.15):
        super().__init__(channels=channels, kh=kh, kw=kw)
        self.attn_floor = attn_floor
        self.param_conv = nn.Sequential(
            nn.Conv2d(channels, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.param_fc = nn.Linear(64, 3)
        nn.init.zeros_(self.param_fc.weight)
        nn.init.zeros_(self.param_fc.bias)
        self.param_head.requires_grad_(False)

    def forward(self, x: torch.Tensor, support: torch.Tensor, fg_attn: Optional[torch.Tensor] = None):
        if fg_attn is None:
            fg_attn = support
        mod_w = (self.attn_floor + (1.0 - self.attn_floor) * fg_attn) * support
        h_feat = self.param_conv(x * mod_w)
        pool_w = fg_attn * support
        has_fg = (pool_w.flatten(1).sum(1) > 1e-5).to(x.dtype)[:, None, None, None]
        w_eff = (pool_w * has_fg + support * (1.0 - has_fg))[:, 0]
        raw_p = self.param_fc(weighted_pool(h_feat, w_eff))
        return self._sample_oriented(x, support, raw_p)


class SelfAttnChannelGate(nn.Module):
    """Target-only channel soft gate driven by self-learned foreground attention A (blocks bg leakage)."""

    def __init__(self, channels: int = 256, hidden: int = 32, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias, 1.5)

    def forward(self, features: torch.Tensor, support: torch.Tensor, fg_attn: torch.Tensor) -> torch.Tensor:
        t_weight = fg_attn * support
        has_t = (t_weight.flatten(1).sum(1) > 1e-6).to(features.dtype)[:, None, None, None]
        w = (t_weight * has_t + support * (1.0 - has_t))[:, 0]
        logits = self.mlp(weighted_pool(features, w))
        return torch.sigmoid(logits / self.temperature)[..., None, None] * support


class SpatialReadout(nn.Module):
    """Projects 256-ch clean content Fc to compact 64-ch spatial descriptors G(Fc) for Stage 2 GPAM."""

    def __init__(self, in_ch: int = 256, out_ch: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return self.net(x) * (valid_mask > 0).to(x.dtype)

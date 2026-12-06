"""BDPA-Net Stage 1: Bidirectional Disentanglement Encoder (Bottom-Up SFDF + Top-Down SSEM).

《面向跨港口 SAR 舰船识别的空频先验感知双向解耦与原型对齐网络》
Self-contained implementation combining:
  - Bottom-Up Spatial-Frequency Dynamic Filtering Module (SFDF, 空频动态滤波模块)
  - Top-Down Structure-Semantic Enhancement Module (SSEM, 结构语义增强模块)
plus OBB-free cross-port background swap, self-learned ship geometry derivation for Stage 2 (GPAM),
and all Stage-1 training losses.
"""
from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .modules import (
    AttnGuidedOrientedRectSCFM,
    CenterBiasedForegroundAttention,
    CICSChannelGate,
    EarlyHFDM,
    OrientedRectSCFM,
    SelfAttnChannelGate,
    SpatialFreqDSDM,
    SpatialReadout,
    build_convnext_sar_backbone,
    grad_reverse,
    weighted_pool,
)


@dataclass
class BHSADMConfig:
    num_classes: int = 8
    num_source_ports: int = 17
    weights_path: Optional[str] = None
    stochastic_depth: float = 0.1
    share_deep_stages: bool = True
    # Architectural switches (BDPA-Net default: SFDF + W_s -> A dual-prior SSEM)
    top_down: bool = True
    use_hfdm: bool = True
    use_sf_proxy: bool = True           # True -> Spatial-Frequency Dynamic Filtering Module (SFDF)
    inject_sf_to_attn: bool = True      # True -> Dual-prior foreground attention (G_center + W_s) in SSEM
    hfdm_groups: int = 4
    use_cics: bool = True
    use_scfm: bool = True
    scfm_kh: int = 3
    scfm_kw: int = 5
    scfm_attn_floor: float = 0.15
    # Regularization & loss weights
    gate_target_mean_min: float = 0.65
    gate_target_mean_max: float = 0.92
    gate_budget_weight: float = 0.02
    fg_attn_area_min: float = 0.05
    fg_attn_area_max: float = 0.45
    fg_attn_area_weight: float = 0.05
    fg_attn_entropy_weight: float = 0.02
    port_fs_weight: float = 0.10
    port_fc_grl_weight: float = 0.05
    invariance_weight: float = 0.15
    # OBB-free cross-port background swap
    real_bg_swap_prob: float = 0.65
    obbfree_protect_radius: float = 14.0


class BHSADMStage1(nn.Module):
    """Complete OBB-free Stage 1 BH-SADM dual-polarization SAR ship encoder."""

    def __init__(self, config: BHSADMConfig):
        super().__init__()
        self.config = config
        self.output_strides = (4, 8, 16)

        # Dual-polarization ConvNeXt-Tiny backbones (shallow independent, deep stages shared)
        self.backbones = nn.ModuleList([
            build_convnext_sar_backbone(config.weights_path, config.stochastic_depth),
            build_convnext_sar_backbone(config.weights_path, config.stochastic_depth),
        ])
        if config.share_deep_stages:
            for idx in (2, 3, 4, 5):
                self.backbones[1][idx] = self.backbones[0][idx]

        # Shallow bottom-up DSDM (standard EarlyHFDM or Spatial-Frequency SF-DSDM)
        if config.use_hfdm:
            dsdm_cls = SpatialFreqDSDM if config.use_sf_proxy else EarlyHFDM
            self.hfdm = nn.ModuleList([dsdm_cls(96, config.hfdm_groups) for _ in range(2)])
        else:
            self.hfdm = None

        # Unify multi-scale channels (96, 192, 384) -> 256
        in_dims = (96, 192, 384)
        self.projections = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Conv2d(d, 256, 1, bias=False), nn.GroupNorm(8, 256), nn.GELU())
                for d in in_dims
            ])
            for _ in range(2)
        ])
        self.integrators = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.GroupNorm(8, 256), nn.GELU())
                for _ in range(3)
            ])
            for _ in range(2)
        ])

        # Clean cross-scale semantic injection (CICS-CGC)
        self.cics_cgc = nn.ModuleList([CICSChannelGate(256) for _ in range(6)]) if config.use_cics else None
        self.fusion_injection_logits = nn.ParameterList([nn.Parameter(torch.zeros(2)) for _ in range(2)])
        self.fusion_mixture_logits = nn.ParameterList([nn.Parameter(torch.zeros(2)) for _ in range(2)])

        # Oriented rectangular sampling (SCFM) at l=0 (16x16) and l=1 (8x8)
        if config.use_scfm:
            scfm_cls = AttnGuidedOrientedRectSCFM if config.top_down else OrientedRectSCFM
            kw = dict(channels=256, kh=config.scfm_kh, kw=config.scfm_kw)
            if config.top_down:
                kw["attn_floor"] = config.scfm_attn_floor
            self.scfm_l0 = nn.ModuleList([scfm_cls(**kw) for _ in range(2)])
            self.scfm_l1 = nn.ModuleList([scfm_cls(**kw) for _ in range(2)])
        else:
            self.scfm_l0 = None
            self.scfm_l1 = None

        # Foreground attention, target-only channel gate, spatial readout
        self.fg_attn = nn.ModuleList([CenterBiasedForegroundAttention(256) for _ in range(6)])
        self.ch_gates = nn.ModuleList([SelfAttnChannelGate(256) for _ in range(6)])
        self.spatial_readouts = nn.ModuleList([SpatialReadout(256, 64) for _ in range(6)])

        # Multi-scale OBB-free classification heads (dual-pol concatenated 128-d -> C)
        self.cls_heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(128), nn.Linear(128, config.num_classes))
            for _ in range(3)
        ])

        # Source-port explicit supervision on Fs + GRL port adversary on Fc
        if config.num_source_ports > 1:
            self.port_head_fs = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, config.num_source_ports))
            self.port_adv_fc = nn.Sequential(
                nn.LayerNorm(256), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, config.num_source_ports)
            )
        else:
            self.port_head_fs = None
            self.port_adv_fc = None

    def forward(self, images: torch.Tensor, valid: torch.Tensor):
        """
        images: [B, 2, 1, 64, 64] normalized VV/VH chips
        valid:  [B, 2, 1, 64, 64] binary validity mask
        """
        masks = tuple(
            F.avg_pool2d(valid.flatten(0, 1).to(images.dtype), s, s).unflatten(0, (len(images), 2))
            for s in self.output_strides
        )
        out = {k: [[None, None] for _ in range(3)] for k in ("content", "spatial", "residual", "gates", "fg_attn")}
        thetas = []
        sf_priors = []

        def align(src, tgt):
            return F.interpolate(src, size=tgt.shape[-2:], mode="bilinear", align_corners=False)

        for pol in range(2):
            x = images[:, pol] * (valid[:, pol] > 0)
            native, supports = [], []
            sf_proxy = None
            for lvl in range(3):
                x = self.backbones[pol][2 * lvl](x)
                x = self.backbones[pol][2 * lvl + 1](x)
                sup = (masks[lvl][:, pol] > 0).to(images.dtype)
                x = x * sup
                if lvl == 0 and self.hfdm is not None:
                    if self.config.use_sf_proxy:
                        x, sf_proxy = self.hfdm[pol](x, sup)
                        sf_priors.append(sf_proxy)
                    else:
                        x = self.hfdm[pol](x, sup)
                native.append(self.projections[pol][lvl](x) * sup)
                supports.append(sup)

            ws_for_attn = sf_proxy if self.config.inject_sf_to_attn else None
            strength = 0.5 * self.fusion_injection_logits[pol].sigmoid()
            beta = self.fusion_mixture_logits[pol].softmax(0)

            # Level 2 (4x4): decouple first into clean coarse semantics Fc_2 and clutter Fs_2
            idx2 = 4 + pol
            p2 = self.integrators[pol][2](native[2] * supports[2]) * supports[2]
            fg2 = self.fg_attn[idx2](p2, supports[2], ws_for_attn)
            g2 = self.ch_gates[idx2](p2, supports[2], fg2)
            fc2, fs2 = g2 * p2, (1.0 - g2) * p2
            sp2 = self.spatial_readouts[idx2](fc2, masks[2][:, pol])

            # Level 1 (8x8): inject clean Fc_2 (if top_down) or raw native[2] (if serial)
            idx1 = 2 + pol
            src1 = fc2 if self.config.top_down else native[2]
            ctx1 = align(src1, native[1]) * supports[1]
            u1 = (native[1] + strength[1] * ctx1) * supports[1]
            if self.cics_cgc is not None:
                u1 = self.cics_cgc[idx1](u1, ctx1, supports[1])
            p1 = self.integrators[pol][1](u1) * supports[1]
            fg1 = self.fg_attn[idx1](p1, supports[1], ws_for_attn)
            if self.scfm_l1 is not None:
                p1, th1 = self.scfm_l1[pol](p1, supports[1], fg1)
                thetas.append(th1)
            g1 = self.ch_gates[idx1](p1, supports[1], fg1)
            fc1, fs1 = g1 * p1, (1.0 - g1) * p1
            sp1 = self.spatial_readouts[idx1](fc1, masks[1][:, pol])

            # Level 0 (16x16): inject softmax-weighted clean Fc_2 & Fc_1
            idx0 = pol
            src0_a = fc2 if self.config.top_down else native[2]
            src0_b = fc1 if self.config.top_down else native[1]
            ctx0 = (beta[0] * align(src0_a, native[0]) + beta[1] * align(src0_b, native[0])) * supports[0]
            u0 = (native[0] + strength[0] * ctx0) * supports[0]
            if self.cics_cgc is not None:
                u0 = self.cics_cgc[idx0](u0, ctx0, supports[0])
            p0 = self.integrators[pol][0](u0) * supports[0]
            fg0 = self.fg_attn[idx0](p0, supports[0], ws_for_attn)
            if self.scfm_l0 is not None:
                p0, th0 = self.scfm_l0[pol](p0, supports[0], fg0)
                thetas.append(th0)
            g0 = self.ch_gates[idx0](p0, supports[0], fg0)
            fc0, fs0 = g0 * p0, (1.0 - g0) * p0
            sp0 = self.spatial_readouts[idx0](fc0, masks[0][:, pol])

            for lvl, (fc, sp, fs, g, fg) in enumerate([(fc0, sp0, fs0, g0, fg0), (fc1, sp1, fs1, g1, fg1), (fc2, sp2, fs2, g2, fg2)]):
                out["content"][lvl][pol] = fc
                out["spatial"][lvl][pol] = sp
                out["residual"][lvl][pol] = fs
                out["gates"][lvl][pol] = g
                out["fg_attn"][lvl][pol] = fg

        result = {k: tuple(torch.stack(v[lvl], dim=1) for lvl in range(3)) for k, v in out.items()}
        result["valid"] = masks
        result["theta"] = torch.stack(thetas, dim=0).mean(dim=0) if thetas else None
        result["sf_prior"] = torch.stack(sf_priors, dim=1) if len(sf_priors) == 2 else None  # [B, 2, 1, 16, 16]
        return result

    def class_logits(self, output: dict) -> torch.Tensor:
        """Multi-scale classification logits [B, 3, C] via foreground-attention pooling."""
        logits = []
        for lvl in range(3):
            sp = output["spatial"][lvl]
            fg = output["fg_attn"][lvl][:, :, 0]
            sup = (output["valid"][lvl][:, :, 0] > 0).to(sp.dtype)
            w = fg * sup
            has_w = (w.flatten(2).sum(-1) > 1e-6).to(sp.dtype)[:, :, None, None]
            pooled = weighted_pool(sp, w * has_w + sup * (1.0 - has_w))
            logits.append(self.cls_heads[lvl](pooled.flatten(1)))
        return torch.stack(logits, dim=1)

    def fg_attn_regularization(self, output: dict) -> torch.Tensor:
        area_pens, ent_pens = [], []
        a_min, a_max = self.config.fg_attn_area_min, self.config.fg_attn_area_max
        for lvl in range(3):
            fg = output["fg_attn"][lvl]
            sup = (output["valid"][lvl] > 0).to(fg.dtype)
            denom = sup.sum((-2, -1)).clamp_min(1.0)
            mean_a = (fg * sup).sum((-2, -1)) / denom
            area_pens.append((F.relu(a_min - mean_a) + F.relu(mean_a - a_max)).mean())
            p = fg.clamp(1e-5, 1.0 - 1e-5)
            ent = -(p * p.log() + (1.0 - p) * (1.0 - p).log())
            ent_pens.append(((ent * sup).sum((-2, -1)) / denom).mean())
        return (
            self.config.fg_attn_area_weight * (sum(area_pens) / 3.0)
            + self.config.fg_attn_entropy_weight * (sum(ent_pens) / 3.0)
        )

    def port_disentangle_losses(self, output: dict, port_ids: torch.Tensor, grl_lambda: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.port_head_fs is None or self.port_adv_fc is None:
            z = output["content"][0].sum() * 0.0
            return z, z
        fs_pools, fc_pools = [], []
        for lvl in range(3):
            fs, fc = output["residual"][lvl], output["content"][lvl]
            sup = (output["valid"][lvl][:, :, 0] > 0).to(fs.dtype)
            fg = output["fg_attn"][lvl][:, :, 0] * sup
            bg = (sup - fg).clamp_min(0.0)
            has_bg = (bg.flatten(2).sum(-1) > 1e-5).to(fs.dtype)[:, :, None, None]
            has_fg = (fg.flatten(2).sum(-1) > 1e-5).to(fs.dtype)[:, :, None, None]
            fs_pools.append(weighted_pool(fs, bg * has_bg + sup * (1.0 - has_bg)).mean(dim=1))
            fc_pools.append(weighted_pool(fc, fg * has_fg + sup * (1.0 - has_fg)).mean(dim=1))
        loss_fs = F.cross_entropy(self.port_head_fs(torch.stack(fs_pools, 0).mean(0)), port_ids)
        loss_fc = F.cross_entropy(self.port_adv_fc(grad_reverse(torch.stack(fc_pools, 0).mean(0), grl_lambda)), port_ids)
        return loss_fs, loss_fc


@torch.no_grad()
def obbfree_cross_port_bg_swap(
    images: torch.Tensor,
    valid: torch.Tensor,
    ports: List[str],
    protect_radius: float = 14.0,
    swap_prob: float = 0.65,
):
    """OBB-free cross-port background swap with soft boundary feathering."""
    b, _, _, h, w = images.shape
    device = images.device
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=images.dtype),
        torch.arange(w, device=device, dtype=images.dtype),
        indexing="ij",
    )
    dist = torch.sqrt((yy - (h - 1) / 2.0) ** 2 + (xx - (w - 1) / 2.0) ** 2)
    outer = torch.clamp((dist - protect_radius) / 4.0, 0.0, 1.0)[None, None, None, :, :]

    changed = images.clone()
    paired = torch.zeros(b, dtype=torch.bool, device=device)
    for i in range(b):
        if torch.rand(1, device=device).item() > swap_prob:
            continue
        diff_port = [j for j in range(b) if ports[j] != ports[i]]
        if not diff_port:
            continue
        donor = diff_port[int(torch.randint(0, len(diff_port), (1,), device=device).item())]
        changed[i] = images[i] * (1.0 - outer[0]) + images[donor] * outer[0]
        changed[i] = changed[i] * (valid[i] > 0).to(images.dtype)
        paired[i] = True
    return changed, paired


def smooth_classification_loss(logits: torch.Tensor, labels: torch.Tensor, label_smoothing: float = 0.05, class_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Multi-scale cross-entropy over logits [B, S, C]."""
    b, s, c = logits.shape
    return F.cross_entropy(
        logits.reshape(b * s, c),
        labels[:, None].expand(b, s).reshape(b * s),
        weight=class_weights,
        label_smoothing=label_smoothing,
    )


def cosine_content_invariance_loss(orig: dict, pert: dict, paired: torch.Tensor) -> torch.Tensor:
    """L2-normalized cosine invariance on clean spatial features within self-learned foreground."""
    if not paired.any():
        return orig["spatial"][0].sum() * 0.0
    losses = []
    for lvl in range(3):
        a = F.normalize(orig["spatial"][lvl][paired], dim=2)
        b = F.normalize(pert["spatial"][lvl][paired], dim=2)
        w = orig["fg_attn"][lvl][paired, :, 0].detach()
        cos_sim = (a * b).sum(dim=2)
        losses.append(((1.0 - cos_sim) * w).sum((-2, -1)) / w.sum((-2, -1)).clamp_min(1e-5))
    return torch.stack(losses, dim=0).mean()


def gate_budget_loss(output: dict, mean_min: float = 0.65, mean_max: float = 0.92) -> torch.Tensor:
    pens = []
    for lvl in range(3):
        g = output["gates"][lvl]
        sup = (output["valid"][lvl] > 0).to(g.dtype)
        m = (g * sup).sum((-2, -1)) / sup.sum((-2, -1)).clamp_min(1.0)
        pens.append((F.relu(mean_min - m) + F.relu(m - mean_max)).mean())
    return sum(pens) / 3.0


@torch.no_grad()
def self_learned_geometry_from_attn(fg_attn_l0: torch.Tensor, max_regions: int = 4):
    """Derive soft longitudinal ship regions & physical (L, W) purely from self-learned fg_attn [H, W]."""
    h, w = fg_attn_l0.shape
    device, dtype = fg_attn_l0.device, fg_attn_l0.dtype
    yy, xx = torch.meshgrid(
        torch.arange(h, device=device, dtype=dtype),
        torch.arange(w, device=device, dtype=dtype),
        indexing="ij",
    )
    wt = fg_attn_l0.clamp_min(0.0)
    total = wt.sum().clamp_min(1e-6)
    cy = (wt * yy).sum() / total
    cx = (wt * xx).sum() / total
    dy, dx = yy - cy, xx - cx
    cov_xx = (wt * dx * dx).sum() / total
    cov_yy = (wt * dy * dy).sum() / total
    cov_xy = (wt * dx * dy).sum() / total
    cov = torch.stack([torch.stack([cov_xx, cov_xy]), torch.stack([cov_xy, cov_yy])])
    evals, evecs = torch.linalg.eigh(cov + 1e-4 * torch.eye(2, device=device, dtype=dtype))
    major = evecs[:, 1]  # eigenvector for largest eigenvalue
    length_px = float(4.0 * math.sqrt(max(evals[1].item(), 0.25)) * 4.0)  # stride 4 -> native px
    width_px = float(4.0 * math.sqrt(max(evals[0].item(), 0.25)) * 4.0)

    # Project pixels onto major axis and split into K soft longitudinal regions
    proj = dx * major[0] + dy * major[1]
    p_std = proj.std().clamp_min(1.0)
    u = (proj / (2.0 * p_std)).clamp(-1.0, 1.0)
    centers = torch.linspace(-0.75, 0.75, max_regions, device=device, dtype=dtype)
    bw = 0.5
    reg_w = torch.exp(-0.5 * ((u[None, :, :] - centers[:, None, None]) / bw) ** 2) * wt[None, :, :]
    mass = reg_w.sum((-2, -1))
    mass = mass / mass.sum().clamp_min(1e-6)
    intervals = torch.stack([centers, torch.full_like(centers, 2.0 / max_regions)], dim=-1)
    return dict(reg_w=reg_w, mass=mass, intervals=intervals, length_px=length_px, width_px=width_px)


# Clean BDPA-Net naming aliases (backward-compatible with BHSADMConfig / BHSADMStage1)
BDPAConfig = BHSADMConfig
BDPAStage1 = BHSADMStage1

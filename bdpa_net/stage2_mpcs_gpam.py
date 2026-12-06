"""BDPA-Net Stage 2: Multi-Port Denoised Centroid Prototypes (MPCS-Centroid) + Geometry-Prior OT Matcher (GPAM).

《面向跨港口 SAR 舰船识别的空频先验感知双向解耦与原型对齐网络》
"""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .modules import weighted_pool
from .stage1_bh_sadm import self_learned_geometry_from_attn


@dataclass
class GPAMConfig:
    num_classes: int = 8
    descriptor_dim: int = 128
    max_regions: int = 4
    sinkhorn_nograd_iters: int = 12
    ot_temperature: float = 0.1
    position_weight: float = 0.2
    size_weight: float = 0.2
    size_tolerance: float = 2.0
    ship_size_weight: float = 0.25
    ship_length_tol: float = 1.4
    ship_width_tol: float = 1.5
    adjacent_scales: bool = True
    prototype_floor: float = 0.05
    prototype_temperature: float = 1.0
    alpha: float = 0.25
    z0_temperature: float = 2.0
    z0_train_drop_prob: float = 0.25
    evidence_temperature: float = 0.15
    gamma: float = 1.0
    match_loss_weight: float = 1.0
    proj_dropout: float = 0.2
    use_sf_dustbin_prior: bool = True   # Explicit W_s-guided Dustbin rejection in partial OT


@torch.no_grad()
def pack_stage1_features(stage1_out: dict, max_regions: int = 4) -> Dict[str, torch.Tensor]:
    """Pack Stage 1 BH-SADM outputs into fixed [B, K, ...] tensors for Stage 2 GPAM."""
    b = stage1_out["spatial"][0].shape[0]
    device = stage1_out["spatial"][0].device
    pooled_g = torch.zeros(b, max_regions, 2, 3, 64, device=device)
    match_valid = torch.ones(b, max_regions, 2, 3, dtype=torch.bool, device=device)
    coverage = torch.zeros(b, max_regions, 2, 3, device=device)
    region_mask = torch.ones(b, max_regions, dtype=torch.bool, device=device)
    mass = torch.zeros(b, max_regions, device=device)
    intervals = torch.zeros(b, max_regions, 2, device=device)
    axis_valid = torch.ones(b, dtype=torch.bool, device=device)
    pol_avail = torch.ones(b, 2, device=device)
    ship_lw = torch.ones(b, 2, device=device)
    sf_energy = torch.ones(b, max_regions, device=device)
    sf_prior = stage1_out.get("sf_prior", None)  # Optional [B, 2, 1, 16, 16] spatial-frequency prior W_s

    for i in range(b):
        fg0 = stage1_out["fg_attn"][0][i, :, 0].mean(dim=0)  # [16, 16]
        geom = self_learned_geometry_from_attn(fg0, max_regions=max_regions)
        mass[i] = geom["mass"]
        intervals[i] = geom["intervals"]
        ship_lw[i, 0], ship_lw[i, 1] = geom["length_px"], geom["width_px"]
        if sf_prior is not None:
            ws_map = sf_prior[i, :, 0].mean(dim=0)  # [16, 16]
            rw0 = geom["reg_w"]                      # [K, 16, 16]
            sf_energy[i] = (ws_map.unsqueeze(0) * rw0).sum(dim=(-2, -1)) / rw0.sum(dim=(-2, -1)).clamp_min(1e-6)
        for p in range(2):
            pol_avail[i, p] = float((stage1_out["valid"][0][i, p] > 0).any().item())
            for lvl in range(3):
                feat = stage1_out["spatial"][lvl][i, p:p + 1]  # [1, 64, H, W]
                rw = geom["reg_w"]
                if rw.shape[-2:] != feat.shape[-2:]:
                    rw = F.interpolate(rw.unsqueeze(1), size=feat.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
                pooled_g[i, :, p, lvl] = weighted_pool(feat.expand(max_regions, -1, -1, -1), rw)
                coverage[i, :, p, lvl] = rw.mean(dim=(-2, -1))
                match_valid[i, :, p, lvl] = pol_avail[i, p] > 0

    return dict(
        pooled_g=pooled_g, match_valid=match_valid, coverage=coverage,
        region_mask=region_mask, mass=mass, intervals=intervals,
        axis_valid=axis_valid, pol_avail=pol_avail, ship_lw=ship_lw,
        sf_energy=sf_energy,
    )


def build_multiport_centroid_prototypes(
    src_pack: Dict[str, torch.Tensor],
    src_labels: List[int],
    src_ports: List[str],
    num_classes: int = 8,
    min_count: int = 1,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """MPCS-Centroid: Aggregate each (class, source_port) group into a denoised centroid prototype
    and construct a strict Leave-One-Port-Out (LOPO) training reference mask.
    """
    uniq_ports = sorted(set(src_ports))
    p2i = {p: i for i, p in enumerate(uniq_ports)}
    labels_np = np.asarray(src_labels, dtype=np.int64)
    ports_np = np.asarray([p2i[p] for p in src_ports], dtype=np.int64)

    groups, ref_labels, ref_ports = [], [], []
    for c in range(num_classes):
        for p_id in range(len(uniq_ports)):
            idx = np.where((labels_np == c) & (ports_np == p_id))[0]
            if len(idx) >= min_count:
                groups.append(torch.as_tensor(idx, dtype=torch.long))
                ref_labels.append(c)
                ref_ports.append(p_id)

    proto_pack = {}
    for k, v in src_pack.items():
        if v.dtype == torch.bool:
            proto_pack[k] = torch.stack([(v[g].float().mean(0) > 0.5) for g in groups], dim=0)
        else:
            proto_pack[k] = torch.stack([v[g].float().mean(0) for g in groups], dim=0)
    mass = proto_pack["mass"] * proto_pack["region_mask"].float()
    proto_pack["mass"] = mass / mass.sum(-1, keepdim=True).clamp_min(1e-6)

    ref_labels_t = torch.tensor(ref_labels, dtype=torch.long)
    ref_ports_t = torch.tensor(ref_ports, dtype=torch.long)
    # Strict LOPO training mask: ship from port p cannot match centroids from port p
    legal_train = torch.as_tensor(ports_np, dtype=torch.long)[:, None] != ref_ports_t[None, :]
    empty = ~legal_train.any(dim=1)
    if empty.any():
        legal_train[empty] = True
    return proto_pack, ref_labels_t, ref_ports_t, legal_train


def sinkhorn_1step_batched(
    scores, valid, q_mass, r_mass, dustbin, temperature=0.1, nograd_iters=12,
    dustbin_row: Optional[torch.Tensor] = None, dustbin_col: Optional[torch.Tensor] = None,
):
    """Dustbin-augmented partial optimal transport (12 no-grad Sinkhorn steps + 1 differentiable step).

    Supports per-region Spatial-Frequency Prior-Aware Dustbin scores (dustbin_row / dustbin_col):
    regions with weak W_s response receive higher dustbin scores and are preferentially routed to
    the rejection slot rather than corrupting ship-to-prototype matching.
    """
    b, r, k, _ = scores.shape
    neg_inf = torch.tensor(-1e4, device=scores.device, dtype=scores.dtype)
    masked = torch.where(valid, scores, neg_inf)

    d_row = dustbin.expand(b, r, k, 1) if dustbin_row is None else dustbin_row
    d_col = dustbin.expand(b, r, 1, k) if dustbin_col is None else dustbin_col
    top = torch.cat([masked, d_row], dim=-1)
    bot = torch.cat([d_col, dustbin.expand(b, r, 1, 1)], dim=-1)
    log_kernel = torch.cat([top, bot], dim=-2) / temperature

    row = torch.cat([q_mass, q_mass.new_ones(b, r, 1)], dim=-1)
    col = torch.cat([r_mass, r_mass.new_ones(b, r, 1)], dim=-1)
    log_row, log_col = row.clamp_min(1e-12).log(), col.clamp_min(1e-12).log()

    u, v = torch.zeros_like(row), torch.zeros_like(col)
    with torch.no_grad():
        lk_det = log_kernel.detach()
        for _ in range(nograd_iters):
            u = log_row - torch.logsumexp(lk_det + v.unsqueeze(-2), dim=-1)
            v = log_col - torch.logsumexp(lk_det + u.unsqueeze(-1), dim=-2)

    u = log_row - torch.logsumexp(log_kernel + v.unsqueeze(-2), dim=-1)
    v = log_col - torch.logsumexp(log_kernel + u.unsqueeze(-1), dim=-2)
    real = torch.exp(log_kernel + u.unsqueeze(-1) + v.unsqueeze(-2))[..., :k, :k] * valid.to(scores.dtype)
    real = real * (q_mass / real.sum(-1).clamp_min(1e-12)).clamp(max=1.0).unsqueeze(-1)
    real = real * (r_mass / real.sum(-2).clamp_min(1e-12)).clamp(max=1.0).unsqueeze(-2)
    return real


class GPAMMatcher(nn.Module):
    """Vectorized Geometry-Prior Partial Optimal Transport Alignment Module (GPAM)."""

    def __init__(self, config: GPAMConfig):
        super().__init__()
        self.config = config
        d = config.descriptor_dim
        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Dropout(config.proj_dropout) if config.proj_dropout > 0 else nn.Identity(),
                nn.Linear(64, d),
                nn.LayerNorm(d),
            )
            for _ in range(6)
        ])
        self.branch_pairs = [
            (p, l, t) for p in range(2) for l in range(3) for t in range(3)
            if abs(l - t) <= (1 if config.adjacent_scales else 0)
        ]
        self.edge_score = nn.Sequential(nn.Linear(2 * d + 13, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.edge_score[-1].weight); nn.init.zeros_(self.edge_score[-1].bias)
        self.prototype_score = nn.Sequential(nn.Linear(4, 16), nn.GELU(), nn.Linear(16, 1))
        nn.init.zeros_(self.prototype_score[-1].weight); nn.init.zeros_(self.prototype_score[-1].bias)
        self.region_attn = nn.Sequential(nn.Linear(64 * 6 + 8, 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.region_attn[-1].weight); nn.init.zeros_(self.region_attn[-1].bias)
        self.dustbin = nn.Parameter(torch.tensor(0.2))
        self.sf_dustbin_scale = nn.Parameter(torch.tensor(0.0))  # zero-init learnable W_s rejection weight

    def _project_tokens(self, packed):
        pooled, mvalid = packed["pooled_g"], packed["match_valid"]
        return torch.stack([
            torch.stack([
                F.normalize(self.projections[3 * p + l](pooled[:, :, p, l]), dim=-1)
                * mvalid[:, :, p, l].unsqueeze(-1).to(pooled.dtype)
                for l in range(3)
            ], dim=2)
            for p in range(2)
        ], dim=2)

    def _region_weights(self, packed):
        mu, rmask = packed["mass"], packed["region_mask"]
        feat = packed["pooled_g"].flatten(2)
        geom = torch.cat([packed["coverage"].flatten(2), packed["intervals"][:, :, 1:2], packed["intervals"][:, :, 0:1].abs()], dim=-1)
        b_score = self.region_attn(torch.cat([feat, geom], dim=-1)).squeeze(-1).masked_fill(~rmask, -1e4)
        log_mu = mu.clamp_min(1e-12).log().masked_fill(~rmask, -1e4)
        attn = torch.softmax(b_score + log_mu, dim=-1) * rmask.to(mu.dtype)
        attn = attn / attn.sum(-1, keepdim=True).clamp_min(1e-12)
        return (1.0 - self.config.alpha) * mu + self.config.alpha * attn

    def forward(self, q_pack, r_pack, z0, ref_labels, ref_ports, legal=None):
        device = z0.device
        b, r, k = z0.shape[0], r_pack["pooled_g"].shape[0], self.config.max_regions
        if legal is None:
            legal = torch.ones(b, r, dtype=torch.bool, device=device)

        q_tok, r_tok = self._project_tokens(q_pack), self._project_tokens(r_pack)
        q_mv, r_mv = q_pack["match_valid"], r_pack["match_valid"]
        avail = torch.cat([
            q_pack["pol_avail"][:, None, None, None, :].expand(b, r, k, k, 2),
            r_pack["pol_avail"][None, :, None, None, :].expand(b, r, k, k, 2),
        ], dim=-1)

        cos_list, logit_list, mask_list = [], [], []
        for p, l, t in self.branch_pairs:
            qv, rv = q_tok[:, None, :, None, p, l, :], r_tok[None, :, None, :, p, t, :]
            cos = (qv * rv).sum(-1).clamp(-1.0, 1.0)
            m = q_mv[:, None, :, None, p, l] & r_mv[None, :, None, :, p, t]
            qc = q_pack["coverage"][:, None, :, None, p, l].expand(b, r, k, k)
            rc = r_pack["coverage"][None, :, None, :, p, t].expand(b, r, k, k)
            lid = torch.cat([F.one_hot(torch.tensor(l, device=device), 3), F.one_hot(torch.tensor(t, device=device), 3)]).to(cos.dtype).view(1, 1, 1, 1, 6).expand(b, r, k, k, 6)
            meta = torch.cat([cos.unsqueeze(-1), qc.unsqueeze(-1), rc.unsqueeze(-1), lid, avail], dim=-1)
            logit = self.edge_score(torch.cat([qv.expand(b, r, k, k, -1), rv.expand(b, r, k, k, -1), meta], dim=-1)).squeeze(-1)
            cos_list.append(cos); logit_list.append(logit); mask_list.append(m)

        b_valid = torch.stack(mask_list, dim=-1)
        beta = torch.softmax(torch.stack(logit_list, dim=-1).masked_fill(~b_valid, -1e4), dim=-1) * b_valid.to(z0.dtype)
        beta = beta / beta.sum(-1, keepdim=True).clamp_min(1e-12)
        appearance = (beta * torch.stack(cos_list, dim=-1)).sum(-1)
        edge_valid = b_valid.any(-1) & legal[:, :, None, None]

        qi, ri = q_pack["intervals"][:, None, :, None, :], r_pack["intervals"][None, :, None, :, :]
        axes = (q_pack["axis_valid"][:, None] & r_pack["axis_valid"][None, :])[:, :, None, None]
        pos_f = torch.where(axes, ((qi[..., 0] - ri[..., 0]).abs() - 0.5 * (qi[..., 1] + ri[..., 1])).clamp_min(0.0), torch.zeros_like(appearance))
        pos_r = torch.where(axes, ((qi[..., 0] + ri[..., 0]).abs() - 0.5 * (qi[..., 1] + ri[..., 1])).clamp_min(0.0), torch.zeros_like(appearance))
        rel_sz = torch.where(axes, ((qi[..., 1].clamp_min(1e-6) / ri[..., 1].clamp_min(1e-6)).log().abs() - math.log(self.config.size_tolerance)).clamp_min(0.0), torch.zeros_like(appearance))

        qlw, rlw = q_pack["ship_lw"][:, None, :], r_pack["ship_lw"][None, :, :]
        d_len = ((qlw[..., 0] / rlw[..., 0].clamp_min(1e-6)).log().abs() - math.log(self.config.ship_length_tol)).clamp_min(0.0)
        d_wid = ((qlw[..., 1] / rlw[..., 1].clamp_min(1e-6)).log().abs() - math.log(self.config.ship_width_tol)).clamp_min(0.0)
        ship_cost = (d_len + 0.5 * d_wid)[:, :, None, None]

        base_pen = self.config.size_weight * rel_sz + self.config.ship_size_weight * ship_cost
        q_mass = q_pack["mass"][:, None, :].expand(b, r, k)
        r_mass = r_pack["mass"][None, :, :].expand(b, r, k)

        if self.config.use_sf_dustbin_prior and ("sf_energy" in q_pack) and ("sf_energy" in r_pack):
            q_sf = q_pack["sf_energy"][:, None, :, None].expand(b, r, k, 1)
            r_sf = r_pack["sf_energy"][None, :, None, :].expand(b, r, 1, k)
            d_row = self.dustbin + self.sf_dustbin_scale * (1.0 - q_sf)
            d_col = self.dustbin + self.sf_dustbin_scale * (1.0 - r_sf)
        else:
            d_row = d_col = None

        plan_f = sinkhorn_1step_batched(
            appearance - self.config.position_weight * pos_f - base_pen, edge_valid, q_mass, r_mass,
            self.dustbin, self.config.ot_temperature, self.config.sinkhorn_nograd_iters,
            dustbin_row=d_row, dustbin_col=d_col,
        )
        plan_r = sinkhorn_1step_batched(
            appearance - self.config.position_weight * pos_r - base_pen, edge_valid, q_mass, r_mass,
            self.dustbin, self.config.ot_temperature, self.config.sinkhorn_nograd_iters,
            dustbin_row=d_row, dustbin_col=d_col,
        )
        app_pos = F.relu(appearance)

        def ev_of(plan):
            rm = plan.sum(-1)
            rate = rm / q_mass.clamp_min(1e-12)
            supp = (plan * app_pos).sum(-1) / rm.clamp_min(1e-12)
            ev = rate * supp
            return ev, rate, supp, (q_mass * ev).sum(-1)

        ev_f, rate_f, supp_f, qual_f = ev_of(plan_f)
        ev_r, rate_r, supp_r, qual_r = ev_of(plan_r)
        use_rev = (qual_r.detach() > qual_f.detach()).unsqueeze(-1)
        ev, rate, supp = torch.where(use_rev, ev_r, ev_f), torch.where(use_rev, rate_r, rate_f), torch.where(use_rev, supp_r, supp_f)
        pair_reg_valid = edge_valid.any(-1)

        stats = torch.stack([rate, supp, b_valid.float().mean(-1).amax(-1), ship_cost.squeeze(-1).expand(b, r, k)], dim=-1)
        proto_logits = self.prototype_score(stats).squeeze(-1) / self.config.prototype_temperature
        omega = self._region_weights(q_pack)

        unique_ports = torch.unique(ref_ports)
        class_ev, class_sup = [], []
        for c in range(self.config.num_classes):
            port_evs, port_vals = [], []
            for pid in unique_ports:
                sel = (ref_labels == c) & (ref_ports == pid)
                if not sel.any():
                    continue
                v_sel, e_sel = pair_reg_valid[:, sel, :], ev[:, sel, :]
                learned = torch.softmax(proto_logits[:, sel, :].masked_fill(~v_sel, -1e4), dim=1) * v_sel.to(z0.dtype)
                learned = learned / learned.sum(1, keepdim=True).clamp_min(1e-12)
                unif = v_sel.to(z0.dtype) / v_sel.sum(1, keepdim=True).clamp_min(1).to(z0.dtype)
                pi = (1.0 - self.config.prototype_floor) * learned + self.config.prototype_floor * unif
                port_evs.append((pi * e_sel).sum(1))
                port_vals.append(v_sel.any(1))
            if port_evs:
                p_val, p_ev = torch.stack(port_vals, dim=1), torch.stack(port_evs, dim=1)
                reg_ev = (p_ev * p_val.to(z0.dtype)).sum(1) / p_val.sum(1).clamp_min(1).to(z0.dtype)
                class_ev.append((omega * reg_ev).sum(-1))
                class_sup.append(p_val.any(dim=(1, 2)))
            else:
                class_ev.append(torch.zeros(b, device=device, dtype=z0.dtype))
                class_sup.append(torch.zeros(b, device=device, dtype=torch.bool))

        evidence, support = torch.stack(class_ev, dim=-1), torch.stack(class_sup, dim=-1)
        z0_eff = z0 / self.config.z0_temperature
        if self.training and self.config.z0_train_drop_prob > 0:
            z0_eff = z0_eff * (torch.rand(b, 1, device=device) >= self.config.z0_train_drop_prob).to(z0.dtype)
        logits = z0_eff + self.config.gamma * evidence / self.config.evidence_temperature
        return dict(logits=logits, evidence=evidence, z0=z0, support=support, omega=omega)

    def loss(self, output: dict, labels: torch.Tensor, class_weights: Optional[torch.Tensor] = None) -> dict:
        w = class_weights.to(labels.device, dtype=output["logits"].dtype) if class_weights is not None else None
        final = F.cross_entropy(output["logits"], labels, weight=w)
        sup = output["support"][torch.arange(len(labels), device=labels.device), labels]
        match = (
            F.cross_entropy(output["evidence"][sup] / self.config.evidence_temperature, labels[sup], weight=w)
            if bool(sup.any()) else output["evidence"].sum() * 0.0
        )
        return dict(total=final + self.config.match_loss_weight * match, final=final, match=match)

"""End-to-end smoke test verifying BDPA-Net Stage 1 (SFDF + SSEM) -> MPCS-Centroid -> Stage 2 (GPAM).

《面向跨港口 SAR 舰船识别的空频先验感知双向解耦与原型对齐网络》
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bdpa_net import (
    BDPAConfig,
    BDPAStage1,
    GPAMConfig,
    GPAMMatcher,
    build_multiport_centroid_prototypes,
    cosine_content_invariance_loss,
    gate_budget_loss,
    obbfree_cross_port_bg_swap,
    pack_stage1_features,
    smooth_classification_loss,
)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running BDPA-Net smoke test on {device}...")

    # 1. Stage 1 BDPA-Net (Default: Bottom-Up SFDF + Top-Down SSEM with W_s -> A, OBB-Free)
    s1_cfg = BDPAConfig(num_classes=8, num_source_ports=4)
    assert s1_cfg.use_sf_proxy and s1_cfg.inject_sf_to_attn and s1_cfg.top_down
    stage1 = BDPAStage1(s1_cfg).to(device)
    s1_params = sum(p.numel() for p in stage1.parameters()) / 1e6

    imgs = torch.randn(8, 2, 1, 64, 64, device=device)
    valid = torch.ones_like(imgs)
    labels = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long, device=device)
    ports = ["PortA", "PortA", "PortB", "PortB", "PortC", "PortC", "PortD", "PortD"]
    port_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long, device=device)

    changed, paired = obbfree_cross_port_bg_swap(imgs, valid, ports)
    orig = stage1(imgs, valid)
    pert = stage1(changed, valid)
    logits_s1 = stage1.class_logits(orig)
    cls_loss = smooth_classification_loss(logits_s1, labels)
    inv_loss = cosine_content_invariance_loss(orig, pert, paired)
    bud_loss = gate_budget_loss(orig)
    fg_loss = stage1.fg_attn_regularization(orig)
    p_fs, p_fc = stage1.port_disentangle_losses(orig, port_ids)
    total_s1 = cls_loss + 0.15 * inv_loss + 0.02 * bud_loss + fg_loss + 0.10 * p_fs + 0.05 * p_fc
    total_s1.backward()
    print(f"  [Stage 1 BDPA-Net] Params={s1_params:.2f} M | logits={tuple(logits_s1.shape)} | loss={total_s1.item():.4f} OK")

    # 2. Pack Stage 1 features -> MPCS-Centroid -> Stage 2 GPAM
    stage1.eval()
    with torch.no_grad():
        out_eval = stage1(imgs, valid)
        z0 = stage1.class_logits(out_eval).mean(dim=1)
        pack = pack_stage1_features(out_eval, max_regions=4)

    r_pack, ref_labels, ref_ports, legal_tr = build_multiport_centroid_prototypes(
        {k: v.cpu() for k, v in pack.items()}, labels.cpu().tolist(), ports, num_classes=8
    )
    gpam = GPAMMatcher(GPAMConfig(num_classes=8)).to(device)
    s2_params = sum(p.numel() for p in gpam.parameters()) / 1e6

    out_s2 = gpam(
        pack,
        {k: v.to(device) for k, v in r_pack.items()},
        z0,
        ref_labels.to(device),
        ref_ports.to(device),
        legal_tr.to(device),
    )
    losses_s2 = gpam.loss(out_s2, labels)
    losses_s2["total"].backward()
    assert out_eval["sf_prior"] is not None and "sf_energy" in pack
    assert gpam.sf_dustbin_scale.grad is not None, "W_s dustbin prior should receive gradients"
    print(
        f"  [Stage 2 GPAM+Ws]  Params={s2_params:.3f} M | centroids={len(ref_labels)} | "
        f"sf_energy={tuple(pack['sf_energy'].shape)} | fused_logits={tuple(out_s2['logits'].shape)} | "
        f"loss={losses_s2['total'].item():.4f} OK"
    )
    print(f"  [Total BDPA-Net]   Params={s1_params + s2_params:.2f} M — ALL CHECKS PASSED!")

    # 3. Verify ablation switch (without spatial-frequency prior: EarlyHFDM only)
    abl_cfg = BDPAConfig(num_classes=8, num_source_ports=4, use_sf_proxy=False, inject_sf_to_attn=False)
    abl_stage1 = BDPAStage1(abl_cfg).to(device)
    abl_out = abl_stage1(imgs, valid)
    abl_loss = smooth_classification_loss(abl_stage1.class_logits(abl_out), labels)
    abl_loss.backward()
    abl_params = sum(p.numel() for p in abl_stage1.parameters()) / 1e6
    print(f"  [Ablation w/o SF]  Params={abl_params:.2f} M | loss={abl_loss.item():.4f} OK")


if __name__ == "__main__":
    main()

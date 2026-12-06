"""BDPA-Net: Spatial-Frequency Prior-Aware Bidirectional Disentanglement and Prototype Alignment Network.

《面向跨港口 SAR 舰船识别的空频先验感知双向解耦与原型对齐网络》

100% OBB-Free Two-Stage Dual-Polarization SAR Ship ATR Architecture (SFDF -> SSEM -> GPAM):
  - Stage 1 (Bidirectional Disentanglement Encoder: SFDF + SSEM):
      * Bottom-Up SFDF (Spatial-Frequency Dynamic Filtering Module, 空频动态滤波模块):
        extracts spatial-frequency prior map W_s to route 3x3 detail vs. 5x5 structure dynamic
        filtering and suppress SAR coherent speckle.
      * Top-Down SSEM (Structure-Semantic Enhancement Module, 结构语义增强模块):
        progressive l=2 -> 1 -> 0 Clean Cross-Scale Semantic Injection (CICS-CGC), Dual-Prior
        Foreground Attention A (spatial center bias + cross-layer W_s injection), Attention-Guided
        Oriented Rectangular Sampling (3x5 SCFM), Target-Only Channel Soft Gating, and OBB-free
        Cross-Port Background Swap & Port Adversarial Disentanglement.
  - Stage 2 (MPCS-Centroid + GPAM):
      * Self-learned ship geometry (principal axis, L/W, soft regions) derived from W_s-calibrated A.
      * Multi-Port Denoised Centroid Prototype Bank (MPCS-Centroid) with Leave-One-Port-Out (LOPO) mask.
      * Geometry-Prior Partial Optimal Transport Alignment Module (GPAM) with explicit W_s-guided Dustbin.
"""
from .modules import (
    AttnGuidedOrientedRectSCFM,
    CenterBiasedForegroundAttention,
    CICSChannelGate,
    EarlyHFDM,
    OrientedRectSCFM,
    SelfAttnChannelGate,
    SFDF,
    SpatialFreqDSDM,
    grad_reverse,
    weighted_pool,
)
from .stage1_bh_sadm import (
    BDPAConfig,
    BDPAStage1,
    BHSADMConfig,
    BHSADMStage1,
    cosine_content_invariance_loss,
    gate_budget_loss,
    obbfree_cross_port_bg_swap,
    self_learned_geometry_from_attn,
    smooth_classification_loss,
)
from .stage2_mpcs_gpam import (
    GPAMConfig,
    GPAMMatcher,
    build_multiport_centroid_prototypes,
    pack_stage1_features,
    sinkhorn_1step_batched,
)

__all__ = [
    "BDPAConfig",
    "BDPAStage1",
    "BHSADMConfig",
    "BHSADMStage1",
    "GPAMConfig",
    "GPAMMatcher",
    "SFDF",
    "SpatialFreqDSDM",
    "EarlyHFDM",
    "CICSChannelGate",
    "CenterBiasedForegroundAttention",
    "OrientedRectSCFM",
    "AttnGuidedOrientedRectSCFM",
    "SelfAttnChannelGate",
    "weighted_pool",
    "grad_reverse",
    "obbfree_cross_port_bg_swap",
    "self_learned_geometry_from_attn",
    "cosine_content_invariance_loss",
    "gate_budget_loss",
    "smooth_classification_loss",
    "build_multiport_centroid_prototypes",
    "pack_stage1_features",
    "sinkhorn_1step_batched",
]

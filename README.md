# BDPA-Net

**《面向跨港口 SAR 舰船识别的空频先验感知双向解耦与原型对齐网络》**  
*Spatial-Frequency Prior-Aware Bidirectional Disentanglement and Prototype Alignment Network (BDPA-Net)*

Official PyTorch core implementation of **BDPA-Net** (`SFDF + SSEM + GPAM`) for cross-port dual-polarization SAR ship recognition.

---

## Architecture Overview

BDPA-Net adopts a two-stage cross-port recognition paradigm: Stage 1 forms a bidirectional progressive disentanglement encoder via bottom-up **SFDF** and top-down **SSEM**, and Stage 2 performs cross-port prototype alignment via **GPAM**:

1. **SFDF（空频动态滤波模块，*Spatial-Frequency Dynamic Filtering Module*）**
   - **空频先验（Spatial-Frequency Prior, $\mathbf{W}_s$）**：仅以每极化 169 个可学习参数融合平滑拉普拉斯与局部差分响应，提取对跨港背景偏移不变的船体空间—频率先验图。
   - **先验引导动态滤波（Prior-Guided Dynamic Filtering）**：由 **局部散射滤波支路**（4 组 $3\times 3$ 动态卷积）与 **空间连续滤波支路**（共享 $5\times 5$ 动态卷积）协同构成，在零衰减纯残差结构下实现相干斑与船体散射结构的前置分离。
2. **SSEM（结构语义增强模块，*Structure-Semantic Enhancement Module*）**
   - 将浅层空频先验 $\mathbf{W}_s$ 跨阶段注入自顶向下（$l=2 \to 1 \to 0$）的前景注意力聚焦图，抑制近岸岸线与海杂波虚警，依次驱动定向矩形采样（$3\times 5$）、跨尺度目标语义注入与跨港背景置换/港口域对抗解耦。
3. **GPAM（几何原型对齐模块，*Geometry-Prior Prototype Alignment Module*）**
   - 基于解耦后的前景图自学习船体主轴与分段几何表征，按“类别—源港口”构建多港去噪质心原型库（`MPCS-Centroid` + 留港掩码训练），并将各分段区域的空频响应显式注入带拒配槽（Dustbin）的几何约束部分最优传输代价，实现跨未见港口的稳健原型对齐。

---

## Repository Structure

```text
BDPA-Net/
├── bdpa_net/
│   ├── __init__.py          # Public API exports
│   ├── modules.py           # Core neural blocks (SFDF, SSEM attention/sampling/gating)
│   ├── stage1_bh_sadm.py    # Stage-1 BDPA-Net bidirectional disentanglement encoder & losses
│   ├── stage2_mpcs_gpam.py  # Stage-2 MPCS-Centroid prototypes & GPAM geometric OT matcher
│   └── demo_smoke_test.py   # Standalone end-to-end forward/backward verification script
├── requirements.txt
└── README.md
```

---

## Installation & Quick Start

```bash
pip install -r requirements.txt
```

Run the standalone end-to-end smoke test (verifies Stage-1 forward/backward + Stage-2 MPCS-Centroid & GPAM):

```bash
python bdpa_net/demo_smoke_test.py
```

### Minimal Usage Example

```python
import torch
from bdpa_net import (
    BDPAConfig,
    BDPAStage1,
    GPAMConfig,
    GPAMMatcher,
    pack_stage1_features,
    build_multiport_centroid_prototypes,
)

# Stage 1: Bidirectional Disentanglement Encoder (SFDF + SSEM)
# Input: [B, 2, 1, 64, 64] VV/VH dual-polarization SAR ship chips
stage1 = BDPAStage1(BDPAConfig(num_classes=8, num_source_ports=17))
out = stage1(images, valid)
z0 = stage1.class_logits(out).mean(dim=1)  # [B, C]

# Stage 2: MPCS-Centroid Prototypes + GPAM (with explicit W_s Dustbin)
pack = pack_stage1_features(out, max_regions=4)
r_pack, ref_labels, ref_ports, legal_train = build_multiport_centroid_prototypes(
    pack, train_labels, train_ports, num_classes=8
)
gpam = GPAMMatcher(GPAMConfig(num_classes=8))
res = gpam(query_pack, r_pack, z0_query, ref_labels, ref_ports, legal_mask)
preds = res["logits"].argmax(dim=1)
```

---

## Dataset Access / 数据集获取

- **OpenSARShip 2.0**：公开双极化 Sentinel-1 SAR 舰船基准数据集，请通过官方渠道获取。
- **MP-SARShip（24 港多港口双极化 SAR 舰船数据集）**：如需获取数据集，请联系作者邮箱：**`yumo@nudt.edu.cn`**。  
  *To request access to the MP-SARShip dataset for academic research, please contact the authors via email: **`yumo@nudt.edu.cn`**.*

---

## Contact

For questions regarding the code or dataset, please contact: **yumo@nudt.edu.cn**.

# -*- coding: utf-8 -*-
"""快通路（B）：稀疏化表征 + 稀疏基元 + 轻量点云筛查网络 + ROI 输出。

模块边界（见《04_分工与交付全流程.md》表 5-1「B｜快通路」行）：

- ``sparse`` —— 稀疏化（体素降采样 / 最远点采样，二选一）与两类稀疏基元
  （局部梯度幅值、局部点密度）。
- ``model``  —— 轻量点云网络的**唯一**实现（PointNet-lite + 残差 MLP）。
- ``roi``    —— 逐点 FDI 预测 → 候选牙位 ROI JSON、掩膜上采样、召回/耗时曲线。

纪律：

1. 本包只做快通路的计算，**不写任何指标实现**；所有对外指标一律由
   ``scripts/evaluate.py`` 调用 ``dp3d/eval/metrics.py`` 产出。
2. 类别数**不得写死**：FDI→下标映射由数据统计得到，随权重一起存盘。
3. 本包不读写 ``results/mask/``（那是 C 的落点），B 的粗掩膜写
   ``results/mask_fast/``。
"""

from __future__ import annotations

__all__ = ["sparse", "model", "roi"]

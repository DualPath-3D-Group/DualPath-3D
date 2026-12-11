# -*- coding: utf-8 -*-
"""DualPath-3D · 方案C：边界窄带图割（S2 / 同学2）。

    E4（成员1 门控修复）
      → 以牙-牙实例边界为种子的边界窄带 B（w 环，B 外硬约束）
      → 一元 −log p_33 + 几何二元项（法向/曲率/边长）的 α-expansion 图割
      → 只回写 B 内标签 + 碎片保险丝（B 内孤岛回滚）
      → E5

最小用法：
    from dualpath3d.fusion import CutConfig, run_case
    res = run_case(pid, verts, faces, prob33, CutConfig())
    res.labels_e5
"""
from .graphcut import CutResult, alpha_expansion, run_cut
from .pipeline import CaseResult, CutConfig, build_band, e4_labels, run_case
from .taxonomy import NUM_CLASSES, GINGIVA, describe

__all__ = [
    "CutConfig", "CutResult", "CaseResult", "run_case", "run_cut",
    "alpha_expansion", "build_band", "e4_labels", "NUM_CLASSES", "GINGIVA",
    "describe",
]
__version__ = "1.0.0"
from .chain import ChainResult, apply_chain, default_cut_config, fdi_to_index, index_to_fdi
__all__ += ["ChainResult", "apply_chain", "default_cut_config", "fdi_to_index", "index_to_fdi"]

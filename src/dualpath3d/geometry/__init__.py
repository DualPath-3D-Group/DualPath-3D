# -*- coding: utf-8 -*-
"""DualPath-3D geometry stage.

The geometry stage turns the semantic tooth mask into connected tooth instances
and assigns an FDI identity:

    semantic tooth mask
      -> 测地距离场 GDT（从牙龈缘往牙冠中心）                 graph.gdist_rim
      -> 牙弓弧长坐标 s（theta * R）                            arch.arch_s
      -> 牙位先验模板 -> 每颗牙一个播种带 (band)                arch.bands_from_positions
      -> 每带一个核心种子 -> 测地 Voronoi 分割                  instances / graph.geodesic_voronoi
      -> 连通域清理                                           graph.clean_cells
      -> 质心沿牙弓排序 + 几何规则分配 FDI + 邻接递增补第三磨牙   fdi.assign_fdi

Public entry points are ``pipeline.segment_case`` and
``regiongrow.region_growing_case``.
"""

__version__ = "1.0.0"
__all__ = ["io", "graph", "arch", "instances", "fdi", "pipeline", "regiongrow"]

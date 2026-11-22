# -*- coding: utf-8 -*-
"""几何 FDI 编号 + 邻接递增补第三磨牙。

FDI 记法
--------
两位数字：十位是象限，个位是牙位。

    上颌  1（右侧，患者右）  2（左侧）
    下颌  4（右侧）          3（左侧）

象限由几何决定：``theta_y`` 的 θ>0 / θ<0 对应两个半弓；再加颌位（文件名里
的 ``upper`` / ``lower``）查表。牙位由「质心沿牙弓弧长的次序」决定，不看
绝对坐标——牙弓大小、中线偏移都只影响间距，不影响次序。

文档给的流程是
    mask → 连通域实例化 → 每颗牙一个块 → 质心沿牙弓弧长排序
         → 判断上下颌 + 左右 → 几何规则分配 FDI → 邻接递增补第三磨牙
本模块就是后三步。
"""
from __future__ import annotations

import numpy as np

from .arch import adjacency_number, number_cells


def q_of_q(sg, jaw):
    """半弓符号 + 颌位 -> FDI 象限号。"""
    return (1 if sg > 0 else 2) if jaw == "upper" else (3 if sg > 0 else 4)


# ------------------------------------------------------------ 三种编号 ----
def assign_by_order(cells, jaw, gap_f=1.55, p_max=8):
    """主路径：质心沿弧长排序 → 从第 1 位起逐个递增 → 空档跳位。

    cells: [dict(sg=, u=, verts=bool mask, id=), ...]（同一侧须已按 u 排序）

    Returns
    -------
    list[(cell_id, fdi, p)]
    """
    out = []
    for sg in (1.0, -1.0):
        cs = sorted([c for c in cells if c["sg"] == sg], key=lambda c: c["u"])
        if not cs:
            continue
        ps = adjacency_number([c["u"] for c in cs], gap_f=gap_f, p_max=p_max)
        q = q_of_q(sg, jaw)
        for c, p in zip(cs, ps):
            out.append((c["id"], q * 10 + p, p))
    return out


def assign_by_seed(seed_pos, jaw):
    """直接采信播种带的位置：带 p 里的种子就是第 p 位。

    前提是齿位先验（``arch.presence``）判得准；在个位位置上和 ``order``
    等价，但远端缺牙时更容易错。
    """
    return [(i, q_of_q(sg, jaw) * 10 + p, p)
            for i, (sg, p, _sd) in enumerate(seed_pos)]


def assign_by_template(cells, C, m0, jaw):
    """模板有序 DP 编号（``arch.number_cells``）。

    每个质心对到最近且保序的模板质心；模板点与质心都可以被跳过，所以缺牙
    与多切都能容错。实验见 docs/C_execution.md 的消融表：frozen_test 上
    0.7524 vs 主路径 0.7460（略好），val 上 0.7742 vs 0.7935（更差）。
    两集方向相反，说明模板依赖的绝对间距在跨集时不如「相邻间距」稳；且
    预测块数一旦多切，模板会把错块也强行编号。因此不设为默认。
    """
    out = []
    for sg in (1.0, -1.0):
        cs = sorted([c for c in cells if c["sg"] == sg], key=lambda c: c["u"])
        if not cs:
            continue
        _a, _d, pairs = number_cells([c["u"] for c in cs], C, m0)
        q = q_of_q(sg, jaw)
        for (pi, j) in pairs:
            out.append((cs[j]["id"], q * 10 + (pi + 1), pi + 1))
    return out


# --------------------------------------------------------- 第三磨牙规则 ----
def third_molar_positions(fdi_labels):
    """返回预测结果里出现的第三磨牙 FDI（18/28/38/48）。"""
    return sorted({f for f in np.unique(fdi_labels) if f and f % 10 == 8})


def third_molar_rule(cells, jaw, arch_len, C, a, d, sb_min=1.0):
    """邻接递增补第三磨牙：一条判据 + 两条编号约束。

    判据（补）
        第 8 位的模板质心在 ``a*C[7] + d``；若牙弓实际延伸 ``arch_len`` 超出
        它 ``sb_min`` mm 以上，说明第三个磨牙位上有实体，开位。

        这是把 ``presence`` 里那条通用的「该位有没有牙」判据用在第 8 位。
        作为通用判据，``sb`` 在全部 8 个牙位上 AUC 0.955（val）/ 0.945
        （frozen），是候选特征里唯一跨集不掉的。但**只看第三磨牙时证据极弱**：
        val 里 0 颗、frozen_test 里只有 3 颗 GT 第三磨牙。本规则只对 1 颗
        （38，sb=5.44）开出了第 8 位，而它的实例 IoU 仍未到 0.5；另 1 颗
        （48，sb=-1.61）没开位，被空档跳位意外编成 48；1 颗（28，sb=-3.66）
        直接漏检。把 sb_min 一路降到 -5 也开不出 28 的位（`presence` 的另外
        两条判据同样不过），全集反而掉 5 颗牙。**结论：第三磨牙规则在本轮没有
        被验证，也没有被解决**，见 ``docs/C_execution.md`` §4.3.1。

    编号约束（递增）
        1. 第 8 位一旦开位，它在排序里排最后，编号为 x8；
        2. 若它前面有空档，``adjacency_number`` 会自动跳过缺失牙位，绝不会
           让第三磨牙顶替第二磨牙的号码。

    返回是否开位，以及判断所依据的 sb 值（便于写失败案例）。
    """
    sb = float(arch_len - (a * C[7] + d))
    return sb > sb_min, sb

# -*- coding: utf-8 -*-
"""牙弓坐标、牙位模板、齿位先验、有序 DP 匹配。

坐标系
------
``theta_y`` 以 mask 顶点均值为原点算方位角，再平移 90° 使前牙区落在 θ≈0；
``arch_s`` 把方位角乘以牙弓中位半径 R，得到沿牙弓的弧长 s（mm）。

为什么用弧长而不是笛卡尔坐标
----------------------------
牙弓是 U 形，一颗前牙的 x 变化 2 mm 可能意味着一整颗牙的位置，而一颗磨牙
的 x 变化 2 mm 只是它宽度的五分之一。θ·R 把整条牙弓「拉直」，让 1 mm 在
前牙和磨牙上是同一个意思——模板、间距判据、补牙规则因此可以统一。

模板（prior5.pkl，在训练集上统计）
----------------------------------
    B[j] : 第 j 与 j+1 个牙位之间的接触点（分界）弧长
    C[j] : 第 j+1 个牙位的质心弧长
    j 从 0 开始；0 表示该牙龈列在训练集里没有样本。

**原始先验里恒牙只有 7 个有效位置**（C[7] == B[6] == B[7] == 0），第三磨牙
在统计上是空的。直接使用会让第 8 位的分带退化成零宽，因此 ``jaw_priors``
按最后一段间距外推：
    B[n]   = B[n-1] + (B[n-1]-B[n-2])
    B[n+1] = B[n]   + 0.9 * step
    C[n]   = C[n-1] + 1.05 * (C[n-1]-C[n-2])
这一步就是文档里「补第三磨牙」的几何前提。
"""
from __future__ import annotations

import numpy as np

#: 每个颌位从 7 个有效位置外推出 8 个位置后的模板（mm）。
#: 网格来自 ``prior5.pkl``，外推由 ``jaw_priors`` 完成，这里直接存结果，
#: 免得发布包再依赖 pickle 文件。
_B_RAW = {
    "upper": [10.05040312, 17.53074732, 25.95324147, 33.72266777,
              39.14846000, 47.76835176, 0.0, 0.0],
    "lower": [6.21987832, 13.02107783, 20.48282546, 28.14324676,
              34.50071538, 42.54297730, 0.0, 0.0],
}
_C_RAW = {
    "upper": [5.40788039, 13.93950825, 21.86098410, 30.67090603,
              37.63537511, 43.58272440, 48.32637597, 0.0],
    "lower": [3.16919696, 9.78466908, 16.64015149, 24.63864300,
              32.08977433, 38.91937795, 44.57173467, 0.0],
}

#: 牙弓尺度 a 与中线偏移 m 对「半牙弓弧长」smax 的线性回归（在 val 上拟合）
A_FIT = {"upper": (0.4742, 0.0105), "lower": (0.5166, 0.0097)}
M_FIT = {"upper": (-0.144, 0.0), "lower": (1.4154, -0.0330)}

#: 存在性判据（在 val 上标定）
N_MIN, DMAX_MIN, SB_MIN = 55.0, 2.5, 1.0


# --------------------------------------------------------------- 坐标 ----
def theta_y(v, mask):
    """mask 顶点的方位角 θ（度，(-180, 180]），前牙区在 θ≈0。"""
    C = v[mask].mean(0)
    ang = np.degrees(np.arctan2(v[:, 1] - C[1], v[:, 0] - C[0]))
    return (ang + 90.0 + 180.0) % 360.0 - 180.0, C


def arch_s(v, mask):
    """弧长坐标 s（mm）。

    Returns
    -------
    th, s, R, C
        th  方位角（度）；θ>0 / θ<0 即左右两个半弓（几何意义上的左右）
        s   th 乘 R 的弧长（mm），带符号
        R   牙弓中位半径（mm）
        C   网格中心
    """
    th, C = theta_y(v, mask)
    R = float(np.median(np.linalg.norm(v[mask, :2] - C[:2], axis=1)))
    return th, np.radians(th) * R, R, C


def jaw_priors(jaw):
    """颌位模板 (B, C)，已把第三磨牙外推补上。"""
    B = np.array(_B_RAW[jaw], float)
    C = np.array(_C_RAW[jaw], float)
    nb = int(np.sum(B > 0))
    step = B[nb - 1] - B[nb - 2]
    B[nb] = B[nb - 1] + step
    B[nb + 1] = B[nb] + step * 0.9
    nc = int(np.sum(C > 0))
    cstep = C[nc - 1] - C[nc - 2]
    C[nc] = C[nc - 1] + cstep * 1.05
    return B, C


def prior_arch(smax_mean, jaw):
    """由半牙弓弧长给出 (尺度 a, 中线偏移 m)。"""
    ca, ka = A_FIT[jaw]
    cm, km = M_FIT[jaw]
    return ca + ka * smax_mean, cm + km * smax_mean


# --------------------------------------------------------------- 分带 ----
def bands_from_positions(C, a, d, pos, smax, dm, band_w=None):
    """牙位 -> 播种带 (p, lo, hi)。

    带边界取相邻虚拟质心的中点。只给 `pos` 里出现的牙位开带，其它位置的
    空间留空——这正是「缺牙不挪动远端牙位」的关键：一个缺失牙位只让出一段
    空带，绝不会让后面的边界整体前移一格。

    ``band_w`` 是「带宽随牙位缩放」：dict {牙位: 乘子}。默认 1.0。弧长坐标
    ``s = θ·R`` 用单个中位半径，在磨牙区把牙冠挤窄（磨牙实际最宽、弧长间距却
    最小），磨牙带需要乘 >1 拉开，前牙带可乘 <1。缩放以该位模板质心 ``cv[p]``
    为中心对称展开，因此带之间可能出现重叠——对 presence（多算点）与取种子
    （窗口收缩）都没有害处。
    """
    cv = {p: a * C[p - 1] + d for p in range(1, 9)}

    def edge(p):
        if p < 1:
            return dm
        if p >= 8:
            return smax
        return 0.5 * (cv[p] + cv[p + 1])

    out = []
    for p in pos:
        lo = dm if p == 1 else edge(p - 1)
        hi = smax if p == 8 else edge(p)
        if band_w and p in band_w:
            w = float(band_w[p])
            center = cv[p]
            lo = center - (center - lo) * w
            hi = center + (hi - center) * w
        out.append((p, float(lo), float(hi)))
    return out


# ------------------------------------------------------------- 存在性 ----
def presence(D, mask, u, smax, C, a, d, n_min=N_MIN, dmax_min=DMAX_MIN,
             sb_min=SB_MIN, band_w=None):
    """逐牙位判断「这一位有没有牙」。

    三个特征各有分工：

    * ``n``    带内 mask 顶点数——整颗缺牙时接近 0；
    * ``dmax`` 带内 GDT 峰值——只剩牙龈缘的薄带时很小；
    * ``sb``   牙弓实际延伸量 ``smax - (a*C[p-1] + d)``，即「超过该牙位模板
      中心还有多远」。缺第二磨牙时，邻牙的溢出会填满第 8 位的一部分，``n``
      和 ``dmax`` 都骗得过去；只有 ``sb`` 能分开。

    三个特征作为「该牙位有没有牙」的判据，在全部 8 个牙位上的 AUC
    （val 192 个牙位 / frozen 384 个，``scripts/fdi_accuracy.py`` 之外的一次性
    统计）：val 上 sb 0.955 / n 0.942 / dmax 0.907；frozen_test 上 sb 0.945 /
    n 0.837 / dmax 0.849。``sb`` 是唯一跨集不掉的，因此用来把守远端牙位。
    **注意**：这是「全部牙位」的判据质量；只看第 8 位时样本太少（val 0 颗、
    frozen 3 颗第三磨牙），不能单独下结论，见 ``docs/C_execution.md`` §4.3.1。
    """
    out = {}
    for p in range(1, 9):
        _, lo, hi = bands_from_positions(C, a, d, [p], smax, d, band_w)[0]
        if hi - lo < 1.5:
            out[p] = False
            continue
        sel = mask & (u >= lo) & (u < hi)
        n = int(sel.sum())
        dmax = float(D[sel].max()) if n else 0.0
        sb = float(smax - (a * C[p - 1] + d))
        out[p] = (n > n_min) and (dmax > dmax_min) and (sb > sb_min)
    return out


# ---------------------------------------------------------- 有序匹配 ----
def dp_match(t, v, sigma=1.2, gam=0.5):
    """模板点 t 与观测点 v 的有序一对一匹配（动态规划）。

    匹配增益 ``max(0, 1-(d/sigma)^2) - gam``：距离超过 sigma 的点宁可两边
    都不匹配（各付 gam），也不强行凑对。模板点和观测点都可以被跳过，正好
    对应「缺牙」与「伪极值」两种情况。
    """
    n, m = len(t), len(v)
    neg = -1e9
    dp = np.full((n + 1, m + 1), neg)
    bt = np.zeros((n + 1, m + 1), np.int8)      # 0 匹配 1 跳模板 2 跳观测
    dp[0, :] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dd = abs(t[i - 1] - v[j - 1])
            g = max(0.0, 1.0 - (dd / sigma) ** 2) - gam
            best = dp[i - 1, j - 1] + g
            b = 0
            if dp[i - 1, j] - gam > best:
                best = dp[i - 1, j] - gam
                b = 1
            if dp[i, j - 1] > best:
                best = dp[i, j - 1]
                b = 2
            dp[i, j] = best
            bt[i, j] = b
    i, j = n, m
    matches = []
    while i > 0 and j > 0:
        if bt[i, j] == 0:
            matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif bt[i, j] == 1:
            i -= 1
        else:
            j -= 1
    matches.reverse()
    return float(dp[n, m]), matches


NUM_A = np.arange(0.86, 1.17 + 1e-9, 0.01)
NUM_D = np.arange(-12.0, 12.0 + 1e-9, 0.20)
NUM_SIG, NUM_GAM, NUM_WM, NUM_LAM = 2.5, 0.45, 0.02, 0.30


def number_cells(us, C, m0, a_grid=None, d_grid=None, sigma=NUM_SIG,
                 gam=NUM_GAM, wm=NUM_WM, lam=NUM_LAM):
    """把「已切好的单元质心弧长」对到牙位模板上，返回 (a, d, pairs)。

    分割先做完再编号：每个单元里恰好一颗牙，模板只需要回答「这个质心是第
    几号牙」。这是一维有序匹配，比让模板直接摆种子的条件数好得多。
    """
    a_grid = NUM_A if a_grid is None else a_grid
    d_grid = NUM_D if d_grid is None else d_grid
    cp = np.array([c for c in C if c > 0])
    us = np.asarray(us, float)
    best = (-1e18, 1.0, 0.0, [])
    if len(us) == 0:
        return 1.0, 0.0, []
    for a in a_grid:
        tb = a * cp
        for d in d_grid:
            sc, pairs = dp_match(tb + d, us, sigma=sigma, gam=gam)
            sc -= lam * ((a - 1.0) / 0.09) ** 2
            sc -= wm * ((d - m0) / 3.0) ** 2
            if sc > best[0]:
                best = (float(sc), float(a), float(d), pairs)
    return best[1], best[2], best[3]


# ------------------------------------------------------- 邻接递增补牙 ----
def adjacency_number(us, gap_f=1.55, p_max=8):
    """邻接递增规则：把沿弧长排好序的单元编号为 1,2,3,...

    唯一的例外是「空档」：相邻两个单元的间距超过 ``gap_f`` 倍中位间距，
    说明中间掉了一颗牙，这一位要跳过去（``p`` 多进一格），否则后面的牙位
    会整体向近中错一格。

    这就是文档里「邻接递增补第三磨牙」在编号侧的实现——它本身不「造」一颗
    牙，它的作用是在第三磨牙**确实存在**时（由 ``presence`` 的 sb 判据开出
    第 8 位播种带）保证编号不会因为中间的缺牙而错位；而在第三磨牙缺失时，
    它保证剩下的牙位仍然拿正确的号码，不会集体错一位。
    """
    us = np.asarray(us, float)
    if len(us) == 0:
        return []
    gaps = np.diff(us)
    exp = float(np.median(gaps)) if len(gaps) else 7.0
    p = 1
    out = []
    for i in range(len(us)):
        if i > 0 and gaps[i - 1] > gap_f * exp:
            p += 1                      # 中间缺一颗牙
        p = min(p, p_max)
        out.append(p)
        p += 1
    return out

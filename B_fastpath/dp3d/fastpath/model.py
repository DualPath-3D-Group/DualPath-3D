# -*- coding: utf-8 -*-
"""快通路的轻量点云筛查网络（B 负责）。

两套结构，``configs/fastpath.yaml`` 的 ``model.arch`` 二选一：

1. ``pointnet`` —— ``PointNetLite``：逐点共享 MLP + 全局 max-pool + 逐点头。
   最轻，但**只有逐点独立特征**，相邻牙位（如 25 与 26 的邻接面）分不开，
   实测量化后牙位实例 IoU 中位数恰好卡在判定线 0.50 上。
2. ``edgeconv`` —— ``EdgeConvPointNet``：在 kNN 局部图上做 ``max_j MLP([x_i, x_j - x_i])``
   （DGCNN 的 EdgeConv），再逐层聚合 + 全局 max-pool + 逐点头。
   局部邻域显式进模型，才能看出「牙与牙龈的交界」「邻牙之间的沟」这些**边界**证据，
   这是本任务真正的难点。

两套的共同纪律：

1. **K 不由代码写死**：``n_classes`` 是构造参数，由训练脚本按数据统计出标签空间后传入，
   并随权重存盘（ckpt 的 ``classes`` 字段）。
2. kNN 图由**数据侧一次性算好并缓存**（稀疏点固定后图也固定），网络里不再算图 ——
   这样 GPU 侧没有 O(M²) 的距离矩阵，4 GB 显存也跑得下，且省掉每轮重复构图的时间。
3. 输出是**逐点**分类，不是全局单标签：下游要按牙位聚合成 ROI 列表。
"""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn

__all__ = ["PointNetLite", "EdgeConvPointNet", "build_model", "model_summary"]


class EdgeConvBlock(nn.Module):
    """EdgeConv：``h_i = max_j MLP([x_i, x_j - x_i])``，``j`` 取 ``x_i`` 的 kNN。"""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim * 2, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, nb: torch.Tensor) -> torch.Tensor:
        """``x (B, M, C)``、``nb (B, M, k)`` → ``(B, M, out_dim)``。"""
        b, m, c = x.shape
        k = int(nb.shape[-1])
        base = x.unsqueeze(2).expand(b, m, k, c)
        flat_idx = nb.reshape(b, m * k).unsqueeze(-1).expand(b, m * k, c)
        neigh = torch.gather(x, 1, flat_idx).reshape(b, m, k, c)
        edge = torch.cat([base, neigh - base], dim=-1).reshape(b * m * k, c * 2)
        h = self.act(self.bn(self.lin(edge))).reshape(b, m, k, -1)
        return self.drop(h).max(dim=2).values


class EdgeConvPointNet(nn.Module):
    """EdgeConv 逐点分割网络：局部图卷积 → 逐层拼接 → 全局池化 → 逐点 FDI 头。"""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        dims: Sequence[int] = (64, 64, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        dims = [int(d) for d in dims]
        self.blocks = nn.ModuleList()
        prev = self.in_dim
        for dim in dims:
            self.blocks.append(EdgeConvBlock(prev, dim, dropout))
            prev = dim
        self.fuse_dim = int(sum(dims))
        self.head = nn.Sequential(
            nn.Linear(self.fuse_dim * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.n_classes),
        )

    def forward(self, x: torch.Tensor, nb: torch.Tensor) -> torch.Tensor:
        """``x (B, M, F)``、``nb (B, M, k)`` → ``logits (B, M, K)``。"""
        b, m, _ = x.shape
        feats = []
        h = x
        for blk in self.blocks:
            h = blk(h, nb)
            feats.append(h)
        h = torch.cat(feats, dim=-1)
        glob = torch.max(h, dim=1, keepdim=True).values.expand(-1, m, -1)
        out = self.head(torch.cat([h, glob], dim=-1).reshape(b * m, -1))
        return out.reshape(b, m, self.n_classes)


class ResidualMLPBlock(nn.Module):
    """逐点残差 MLP 块：``Linear-BN-ReLU-Linear-BN`` + 残差。

    输入输出都是展平后的 ``(P, C)``（``P = B × M``，即「把点当样本」）。
    ``BatchNorm1d`` 因而沿「全部点」统计，这对逐点 MLP 是正确口径，
    也避免 ``(B, C, M)`` 转置在点数变化时的额外拷贝。
    """

    def __init__(self, dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        h = self.act(self.bn1(self.fc1(x)))
        h = self.drop(self.bn2(self.fc2(h)))
        return self.act(h + identity)


class PointNetLite(nn.Module):
    """逐点 FDI 分类的轻量点云网络。"""

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        hidden: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.n_classes = int(n_classes)
        self.hidden = int(hidden)

        self.stem = nn.Sequential(
            nn.Linear(self.in_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.pre = nn.Sequential(
            nn.Linear(64, self.hidden),
            nn.BatchNorm1d(self.hidden),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(self.hidden, dropout) for _ in range(int(n_blocks))]
        )
        self.head = nn.Sequential(
            nn.Linear(self.hidden * 2, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, self.n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x (B, M, F)`` → ``logits (B, M, K)``。"""
        b, m, _ = x.shape
        # 逐点 MLP 等价于把 (B, M) 展平成 (B*M,) 个样本后过 1x1 卷积；
        # 显式展平后 BatchNorm 的统计落在「点」这一维（训练更稳）。
        flat = x.reshape(b * m, -1)
        h = self.stem(flat)
        h = self.pre(h)
        for blk in self.blocks:
            h = blk(h)
        h = h.reshape(b, m, self.hidden)

        glob = torch.max(h, dim=1, keepdim=True).values.expand(-1, m, -1)
        out = self.head(torch.cat([h, glob], dim=-1).reshape(b * m, -1))
        return out.reshape(b, m, self.n_classes)


def build_model(
    cfg: Dict[str, object], in_dim: int, n_classes: int
) -> nn.Module:
    """按 ``configs/fastpath.yaml`` 的 ``model`` 节构造网络（阈值全部来自配置）。"""
    arch = str(cfg.get("arch", "edgeconv")).strip().lower()
    dropout = float(cfg.get("dropout", 0.1))
    if arch == "pointnet":
        return PointNetLite(
            in_dim=int(in_dim),
            n_classes=int(n_classes),
            hidden=int(cfg.get("hidden", 128)),
            n_blocks=int(cfg.get("blocks", 2)),
            dropout=dropout,
        )
    if arch == "edgeconv":
        dims = cfg.get("dims") or [64, 64, 128]
        return EdgeConvPointNet(
            in_dim=int(in_dim),
            n_classes=int(n_classes),
            dims=[int(d) for d in dims],
            dropout=dropout,
        )
    raise ValueError("未知网络结构 arch=%r：只允许 pointnet / edgeconv" % (arch,))


def forward_model(
    model: nn.Module, feat: torch.Tensor, nb: torch.Tensor = None
) -> torch.Tensor:
    """统一前向：PointNetLite 不吃图，EdgeConv 吃图；由结构自己决定，不在脚本里分支。"""
    if isinstance(model, EdgeConvPointNet):
        if nb is None:
            raise ValueError("EdgeConvPointNet 需要 kNN 图 nb，但调用方没有传")
        return model(feat, nb)
    return model(feat)


def model_summary(model: nn.Module) -> Dict[str, int]:
    """参数量统计（写进交接文档用，答辩问「多轻」时有数可答）。"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"params_total": int(total), "params_trainable": int(trainable)}

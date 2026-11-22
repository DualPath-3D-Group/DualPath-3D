# -*- coding: utf-8 -*-
"""快通路的单例推理（B 负责）：稀疏点 → 逐点 FDI 概率 → ROI + 全分辨率掩膜。

``train_fast.py`` 用它做验证集选点，``infer_fast.py`` 用它做正式推理，
两条路径共用同一份实现 —— 避免「训练时的验证口径」和「推理时的输出口径」漂移。

权重文件里存的不只是 ``state_dict``，还有复现一份结果所需的全部信息：
``classes``（标签空间）、``in_dim``、``model`` 超参、``sparse`` 设置、``commit``、
``config_hash``。缺任何一项，这份权重就不可复现，按纪律视为无效。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import loaders
from . import model as model_lib
from . import roi as roi_lib

__all__ = [
    "FastPathPredictor",
    "FastPathEnsemble",
    "load_checkpoint",
    "threshold_labels",
    "threshold_binary_labels",
]


def jaw_name(pid: str) -> str:
    """病例号 → ``upper`` / ``lower``（未知时按 ``upper`` 处理，并在装配阶段暴露）。"""
    from .dataset import jaw_flag

    flag = float(jaw_flag(pid))
    if flag == 0.0:
        return "lower"
    return "upper"


def load_checkpoint(path: Any, device: str = "cpu") -> Dict[str, Any]:
    """读快通路权重，返回一个普通 dict（含 ``state_dict`` 与全部元信息）。"""
    import torch

    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError(
            "%s 不是合法的快通路权重：缺少 state_dict（须由 scripts/train_fast.py 产出）" % path
        )
    if "classes" not in ckpt:
        raise ValueError(
            "%s 权重缺少 classes（标签空间）：按纪律，权重缺元信息即视为无效" % path
        )
    return ckpt


class FastPathPredictor:
    """把「一例牙颌网格」变成「ROI JSON 内容 + 全分辨率 FDI 掩膜」。"""

    def __init__(self, ckpt: Dict[str, Any], cfg: Dict[str, Any], device: str = None) -> None:
        import torch

        self.cfg = cfg
        self.classes: List[int] = [int(c) for c in ckpt["classes"]]
        self.task = str(ckpt.get("task", "fdi")).strip().lower()
        self.in_dim = int(ckpt.get("in_dim", 5))
        requested = str(device or cfg.get("train", {}).get("device", "cuda"))
        self.device = torch.device(
            requested if (requested != "cuda" or torch.cuda.is_available()) else "cpu"
        )
        if requested.startswith("cuda") and self.device.type == "cpu":
            print("[fastpath] ⚠ 配置要求 cuda 但当前不可用，已自动退到 cpu 运行")
        model_cfg = ckpt.get("model", cfg.get("model", {}))
        self.model = model_lib.build_model(
            model_cfg, in_dim=self.in_dim, n_classes=len(self.classes)
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.ckpt_meta = {k: v for k, v in ckpt.items() if k != "state_dict"}

    # -- 逐点概率 ---------------------------------------------------------
    def predict_probs(self, feat: np.ndarray) -> np.ndarray:
        """``feat (M, F)`` → 逐点 softmax 概率 ``(M, K)``（不含 kNN 图的退化路径）。"""
        return self.predict_probs_graph(feat, None)

    def predict_probs_graph(self, feat: np.ndarray, nb: np.ndarray) -> np.ndarray:
        """带 kNN 图的前向 + 测试时增强（TTA）；``nb (M, k)`` 为邻居下标。

        TTA 的每个变体都是**保标签的刚性变换**（绕牙弓法向的小角度旋转、小幅缩放），
        把它们的 softmax 平均起来当作最终概率。对「同一颗牙在不同患者上形状略有差别」
        这种扰动，平均比单次前向稳得多，且只花几次前向的时间。
        """
        import torch

        with torch.no_grad():
            nb_t = None
            if nb is not None:
                nb_t = torch.from_numpy(np.asarray(nb, dtype=np.int64)[None]).to(self.device)

            def _softmax(f: np.ndarray) -> np.ndarray:
                x = torch.from_numpy(np.ascontiguousarray(f, dtype=np.float32)[None]).to(
                    self.device
                )
                logits = model_lib.forward_model(self.model, x, nb_t)
                return torch.softmax(logits, dim=-1)[0].cpu().numpy().astype(np.float64)

            tta_cfg = self.cfg.get("tta", {}) or {}
            n_tta = int(tta_cfg.get("n", 1))
            base = _softmax(np.asarray(feat, dtype=np.float32))
            if n_tta <= 1:
                return base
            rot_deg = float(tta_cfg.get("rot_deg", 5.0))
            scale_j = float(tta_cfg.get("scale", 0.04))
            polar = str(
                (self.ckpt_meta.get("features", {}) or {}).get(
                    "coord_mode", (self.cfg.get("features", {}) or {}).get("coord_mode", "")
                )
            ).strip().lower() == "polar"
            from . import sparse as sparse_ops

            angles = np.linspace(-rot_deg, rot_deg, n_tta)[1:]
            acc = base.copy()
            n_used = 1
            for i, ang in enumerate(angles):
                f = np.array(feat, dtype=np.float32, copy=True)
                th = float(ang) * np.pi / 180.0
                rot = np.array(
                    [[np.cos(th), -np.sin(th), 0.0],
                     [np.sin(th), np.cos(th), 0.0],
                     [0.0, 0.0, 1.0]]
                )
                sparse_ops.set_coords(
                    f, np.asarray(f[:, :3], dtype=np.float64) @ rot.T, polar=polar
                )
                acc += _softmax(f)
                n_used += 1
                if scale_j > 0:
                    g = np.array(feat, dtype=np.float32, copy=True)
                    scale = 1.0 + (scale_j if i % 2 == 0 else -scale_j)
                    sparse_ops.set_coords(
                        g, np.asarray(g[:, :3], dtype=np.float64) * scale, polar=polar
                    )
                    acc += _softmax(g)
                    n_used += 1
            return acc / float(n_used)

    # -- 单例 -------------------------------------------------------------
    def predict_case(
        self,
        mesh: loaders.Mesh,
        feat: np.ndarray,
        indices: np.ndarray,
        score_threshold: Optional[float] = None,
        min_points: Optional[int] = None,
        radius_percentile: Optional[float] = None,
        nb: np.ndarray = None,
    ) -> Dict[str, Any]:
        """跑一例，返回 ``probs / 稀疏与全分辨率标签 / 实例 / ROI``。"""
        roi_cfg = self.cfg.get("roi", {}) or {}
        sparse_vertices = np.asarray(mesh.vertices, dtype=np.float64)[np.asarray(indices)]
        if nb is None:
            from . import sparse as sparse_ops
            graph_k = int(
                (self.cfg.get("sparse", {}) or {}).get(
                    "graph_k", (self.ckpt_meta.get("sparse", {}) or {}).get("graph_k", 12)
                )
            )
            nb, _ = sparse_ops.knn_neighbors(sparse_vertices, graph_k)
        probs_raw = self.predict_probs_graph(feat, nb)
        smooth_cfg = self.cfg.get("smooth", {}) or {}
        probs = roi_lib.smooth_probs(
            sparse_vertices,
            probs_raw,
            k=int(smooth_cfg.get("k", 8)),
            alpha=float(smooth_cfg.get("alpha", 0.35)),
            iters=int(smooth_cfg.get("iters", 1)),
        )
        sparse_fdi = np.asarray(
            [self.classes[int(i)] for i in np.argmax(probs, axis=1)], dtype=np.int32
        )
        logp_sparse = np.log(np.clip(probs, 1e-12, None))
        refine_cfg = self.cfg.get("refine", {}) or {}
        beta = float(refine_cfg.get("beta", 0.0))
        if beta > 0.0:
            # 精修在**全分辨率网格**上做：提示项是稀疏点对数概率最近邻上采样后的结果，
            # 平滑项走网格一阶邻域。输出直接就是逐顶点标签，不再走「稀疏 argmax 再上采样」。
            idx_full = roi_lib.nearest_ref_indices(mesh.vertices, sparse_vertices)
            cls_idx = roi_lib.refine_labels_mrf(
                mesh.faces, logp_sparse[idx_full], beta=beta,
                iters=int(refine_cfg.get("iters", 5)),
            )
            # MRF 返回的是**类别下标**；对外口径必须换回 FDI 码（GT 是 FDI 码）
            labels_full = np.asarray(self.classes, dtype=np.int32)[cls_idx]
        else:
            labels_full = roi_lib.upsample_labels(mesh.vertices, sparse_vertices, sparse_fdi)
        arch_cfg = self.cfg.get("arch_refine", {}) or {}
        if bool(arch_cfg.get("enabled", False)):
            labels_full, instances_full, arch_info = roi_lib.arch_order_refine(
                mesh.vertices,
                mesh.faces,
                labels_full,
                indices,
                logp_sparse,
                self.classes,
                roi_lib.arch_fdi_order(jaw_name(mesh.pid)),
                min_component_points=int(arch_cfg.get("min_component_points", 4)),
            )
        else:
            arch_info = {}
            instances_full = loaders.instances_from_labels(mesh.faces, labels_full)
        if score_threshold is not None and float(score_threshold) > 0.0:
            labels_full = threshold_labels(
                probs,
                sparse_vertices,
                mesh.vertices,
                self.classes,
                float(score_threshold),
                faces=mesh.faces,
                refine_cfg=self.cfg.get("refine", {}) or {},
            )
            instances_full = loaders.instances_from_labels(mesh.faces, labels_full)
        calibration_info: Dict[str, Any] = {}
        cal_cfg = self.cfg.get("binary_calibration", {}) or {}
        if self.task == "binary" and bool(cal_cfg.get("enabled", False)):
            pred_fraction = float(np.mean(labels_full != 0))
            min_fraction = float(cal_cfg.get("min_pred_fraction", 0.30))
            calibration_info = {
                "enabled": True,
                "pred_fraction_before": pred_fraction,
                "min_pred_fraction": min_fraction,
                "triggered": pred_fraction < min_fraction,
            }
            if pred_fraction < min_fraction:
                # 仅在整块漏检时按训练集前景先验做排序阈值回退。模型在本数据上
                # 的排序 AUC 很稳定，失效主要是正类概率整体偏低；用固定 0.5 会把
                # 整例判成牙龈。该规则不读取 GT，也不改变正常病例。
                keep_fraction = float(cal_cfg.get("fallback_fraction", 0.4462))
                positive = np.asarray(probs[:, 1], dtype=np.float64)
                cut = float(np.quantile(positive, 1.0 - keep_fraction))
                sparse_binary = (positive >= cut).astype(np.int32)
                labels_full = roi_lib.upsample_labels(
                    mesh.vertices, sparse_vertices, sparse_binary
                )
                instances_full = loaders.instances_from_labels(mesh.faces, labels_full)
                calibration_info.update(
                    {
                        "fallback_fraction": keep_fraction,
                        "positive_threshold": cut,
                        "pred_fraction_after": float(np.mean(labels_full != 0)),
                    }
                )
        roi_json = roi_lib.assemble_roi(
            pid=mesh.pid,
            sparse_points=sparse_vertices,
            probs=probs,
            classes=self.classes,
            min_points=int(min_points if min_points is not None else roi_cfg.get("min_points", 4)),
            radius_percentile=float(
                radius_percentile
                if radius_percentile is not None
                else roi_cfg.get("radius_percentile", 95.0)
            ),
            score_threshold=float(
                score_threshold
                if score_threshold is not None
                else roi_cfg.get("score_threshold", 0.0)
            ),
        )
        return {
            "pid": mesh.pid,
            "probs": probs,
            "probs_raw": probs_raw,
            "nb": nb,
            "sparse_fdi": sparse_fdi,
            "labels_full": labels_full,
            "instances_full": instances_full,
            "sparse_fdi": sparse_fdi,
            "labels_sparse_argmax": roi_lib.upsample_labels(
                mesh.vertices, sparse_vertices, sparse_fdi
            ),
            "arch_info": arch_info,
            "calibration": calibration_info,
            "roi": roi_json,
            "sparse_vertices": sparse_vertices,
        }

    # -- 批量（验证/扫描用） ----------------------------------------------
    def evaluate_split(
        self,
        pids: Sequence[str],
        cache: Any,
        iou_thr: float = 0.5,
        score_threshold: Optional[float] = None,
    ) -> Tuple[float, np.ndarray, List[Dict[str, Any]]]:
        """在给定病例上算牙位召回（用 A 的 ``metrics.recall_localization``，不另写口径）。

        返回 ``(平均召回, 逐例召回数组, 逐例明细)``。
        """
        from ..eval import metrics

        recalls: List[float] = []
        rows: List[Dict[str, Any]] = []
        for pid in pids:
            item = cache.build(pid)
            mesh = loaders.load_mesh(pid)
            out = self.predict_case(
                mesh, item["feat"], item["indices"],
                score_threshold=score_threshold, nb=item.get("nb"),
            )
            labels = out["labels_full"]
            if score_threshold is not None:
                labels = threshold_labels(
                    out["probs"],
                    out["sparse_vertices"],
                    mesh.vertices,
                    self.classes,
                    float(score_threshold),
                )
            instances = loaders.instances_from_labels(mesh.faces, labels)
            recall, _ = metrics.recall_localization(
                labels, instances, mesh.labels, mesh.instances, iou_thr
            )
            recalls.append(float(recall))
            rows.append({"pid": pid, "recall": float(recall)})
        arr = np.asarray(recalls, dtype=np.float64)
        mean = float(arr.mean()) if arr.size else 0.0
        return mean, arr, rows

    def evaluate_binary_split(
        self,
        pids: Sequence[str],
        cache: Any,
        score_threshold: Optional[float] = None,
    ) -> Tuple[float, np.ndarray, List[Dict[str, Any]]]:
        """在给定病例上评价二分类前景 Dice，返回 ``(均值, 逐例Dice, 明细)``。"""
        if self.task != "binary":
            raise ValueError("evaluate_binary_split 只适用于 task=binary 权重")
        scores: List[float] = []
        rows: List[Dict[str, Any]] = []
        for pid in pids:
            item = cache.build(pid)
            mesh = loaders.load_mesh(pid)
            out = self.predict_case(
                mesh, item["feat"], item["indices"],
                score_threshold=score_threshold, nb=item.get("nb"),
            )
            labels = out["labels_full"]
            if score_threshold is not None:
                labels = threshold_labels(
                    out["probs"], out["sparse_vertices"], mesh.vertices,
                    self.classes, float(score_threshold),
                )
            values = roi_lib.binary_case_metrics(labels, mesh.labels)
            scores.append(float(values["dice"]))
            rows.append({"pid": pid, **values})
        arr = np.asarray(scores, dtype=np.float64)
        mean = float(arr.mean()) if arr.size else 0.0
        return mean, arr, rows


def threshold_labels(
    probs: np.ndarray,
    sparse_vertices: np.ndarray,
    vertices: np.ndarray,
    classes: Sequence[int],
    score_threshold: float,
    faces: np.ndarray = None,
    refine_cfg: Dict[str, Any] = None,
) -> np.ndarray:
    """按置信度阈值重算掩膜：置信度低于阈值的稀疏点判为背景 0，再铺回全分辨率。

    ``faces`` 与 ``refine_cfg`` 都给定时，走与正式推理同一条 MRF 精修路径，
    保证 PR 曲线上的每个点都是**同一条推理链路**下的结果，不是两套口径。
    """
    import numpy as np

    conf = probs.max(axis=1)
    keep = conf >= float(score_threshold)
    p = np.array(probs, dtype=np.float64, copy=True)
    p[~keep, :] = 0.0
    p[~keep, 0] = 1.0
    d = dict(refine_cfg or {})
    beta = float(d.get("beta", 0.0))
    if faces is not None and beta > 0.0:
        logp = np.log(np.clip(p, 1e-12, None))
        idx_full = roi_lib.nearest_ref_indices(vertices, sparse_vertices)
        cls_idx = roi_lib.refine_labels_mrf(
            faces, logp[idx_full], beta=beta, iters=int(d.get("iters", 5))
        )
        return np.asarray(classes, dtype=np.int32)[cls_idx]
    fdi = np.asarray([classes[int(i)] for i in np.argmax(p, axis=1)], dtype=np.int32)
    return roi_lib.upsample_labels(vertices, sparse_vertices, fdi)


def threshold_binary_labels(
    probs: np.ndarray,
    sparse_vertices: np.ndarray,
    vertices: np.ndarray,
    positive_threshold: float,
) -> np.ndarray:
    """按「正类概率 >= 阈值」生成二分类全分辨率标签。"""
    positive = np.asarray(probs, dtype=np.float64)[:, 1]
    sparse_labels = (positive >= float(positive_threshold)).astype(np.int32)
    return roi_lib.upsample_labels(vertices, sparse_vertices, sparse_labels)


class FastPathEnsemble(FastPathPredictor):
    """多权重集成：同一套输入，把几个独立训练的网络的 softmax **平均**后再判决。

    为什么值得做：本任务的错误是**整颗牙的 FDI 判错**（见 ``docs/fastpath.md`` §4.4 的
    量化结论），这种系统性错误在不同随机种子的模型之间并不同步；平均概率能把它压下去，
    而随机错点本来就便宜（评测口径对随机错点极不敏感）。

    纪律：**集成只用训练侧的种子多样性**，不靠验证集或冻结集挑成员 ——
    否则就是把测试集信息漏进了推理链路。
    """

    def __init__(self, ckpts: Sequence[Dict[str, Any]], cfg: Dict[str, Any], device: str = None):
        if not ckpts:
            raise ValueError("集成至少需要一个权重")
        super().__init__(ckpts[0], cfg, device=device)
        import torch

        self.members = [self.model]
        for extra in ckpts[1:]:
            if [int(c) for c in extra["classes"]] != self.classes:
                raise ValueError("集成成员的标签空间不一致，不能直接平均概率")
            sub = FastPathPredictor(extra, cfg, device=device)
            self.members.append(sub.model)
        self._torch = torch

    def predict_probs_graph(self, feat: np.ndarray, nb: np.ndarray) -> np.ndarray:
        import numpy as np

        torch = self._torch
        nb_t = None
        if nb is not None:
            nb_t = torch.from_numpy(np.asarray(nb, dtype=np.int64)[None]).to(self.device)
        x = torch.from_numpy(np.asarray(feat, dtype=np.float32)[None]).to(self.device)
        acc = None
        with torch.no_grad():
            for member in self.members:
                logits = model_lib.forward_model(member, x, nb_t)
                p = torch.softmax(logits, dim=-1)[0]
                acc = p if acc is None else acc + p
        return (acc / float(len(self.members))).cpu().numpy().astype(np.float64)

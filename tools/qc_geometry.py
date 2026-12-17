#!/usr/bin/env python3
"""逐例几何体检：ASD、边界 F1、逐牙包围尺寸。输出 JSON，供 data.js 使用。

用法：python tools/qc_geometry.py --gt data/processed --pred results/mask_inst --out qc.json
ASD  = 预测牙面↔真值牙面双向最近点距离的平均（mm）
BF1  = 边界顶点集合 F1（边界=与邻接面标签不同的顶点；同一顶点索引严格重合、无容差）
逐牙 : 沿牙弓切线×法向的包围尺寸（含颈缘，比卡尺量的近远中径大 15% 左右）
"""
import argparse, glob, json, os
import numpy as np
from scipy.spatial import cKDTree


def boundary(lab, faces):
    b = np.zeros(len(lab), bool)
    f = faces.reshape(-1, 3); a, c, d = f[:, 0], f[:, 1], f[:, 2]
    diff = (lab[a] != lab[c]) | (lab[c] != lab[d]) | (lab[a] != lab[d])
    b[np.unique(np.concatenate([a[diff], c[diff], d[diff]]))] = True
    return b


def tooth_sizes(v, faces, lab):
    rows = []
    for quad in (1, 2, 3, 4):
        fdis = sorted(int(x) for x in np.unique(lab) if x > 0 and int(x) // 10 == quad)
        if len(fdis) < 2:
            continue
        cen = {fd: v[lab == fd].mean(0) for fd in fdis}
        C = np.mean([cen[fd] for fd in fdis], axis=0)
        ref = cen[fdis[0]] - C
        order = sorted(fdis, key=lambda fd: np.arctan2(np.dot(cen[fd] - C, ref),
                                                      np.dot(cen[fd] - C, np.cross(ref, [0, 0, 1.0]))))
        P = np.array([cen[fd] for fd in order])
        for i, fd in enumerate(order):
            if i == 0: t = P[1] - P[0]
            elif i == len(order) - 1: t = P[-1] - P[-2]
            else: t = P[i + 1] - P[i - 1]
            t = t / np.linalg.norm(t); n = np.cross(t, [0, 0, 1.0]); n /= np.linalg.norm(n)
            w = v[lab == fd] - cen[fd]
            A = np.stack([w @ t, w @ n], 1)
            val, vec = np.linalg.eigh(np.cov(A.T))
            axes = [vec[:, 1], vec[:, 0]]
            md_ax, bl_ax = axes if abs(axes[0][0]) >= abs(axes[1][0]) else (axes[1], axes[0])
            tri = faces.reshape(-1, 3)
            m = (lab[tri[:, 0]] == fd) & (lab[tri[:, 1]] == fd) & (lab[tri[:, 2]] == fd)
            T = v[tri[m]]
            area = float(0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum())
            rows.append(dict(fdi=fd, md=round(float(np.ptp(A @ md_ax)), 2),
                             bl=round(float(np.ptp(A @ bl_ax)), 2), area=round(area, 1)))
    return sorted(rows, key=lambda r: r['fdi'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', default='data/processed')
    ap.add_argument('--pred', default='results/mask_inst')
    ap.add_argument('--out', default='qc.json')
    a = ap.parse_args()
    qc, sizes = {}, {}
    for f in sorted(glob.glob(os.path.join(a.pred, '*_inst.npz'))):
        pid = os.path.basename(f).replace('_inst.npz', '')
        gp = os.path.join(a.gt, pid + '.npz')
        if not os.path.exists(gp):
            continue
        g = np.load(gp, allow_pickle=True); p = np.load(f, allow_pickle=True)
        v = np.asarray(g['vertices'], float); faces = np.asarray(g['faces'])
        gl = np.asarray(g['labels']).reshape(-1); pl = np.asarray(p['labels']).reshape(-1)
        bg, bp = boundary(gl, faces), boundary(pl, faces)
        bf1 = 2 * (bg & bp).sum() / max(1, bg.sum() + bp.sum())
        gt, pr = v[gl > 0], v[pl > 0]
        asd = (cKDTree(pr).query(gt)[0].mean() + cKDTree(gt).query(pr)[0].mean()) / 2
        qc[pid] = dict(bf1=round(float(bf1), 4), asd=round(float(asd), 4))
        sizes[pid] = tooth_sizes(v, faces, gl)
    json.dump(dict(qc=qc, toothsize=sizes), open(a.out, 'w'), indent=0)
    print(f'{len(qc)} cases → {a.out}')
    print('ASD mean', round(float(np.mean([q["asd"] for q in qc.values()])), 4),
          'BF1 mean', round(float(np.mean([q["bf1"] for q in qc.values()])), 4))


if __name__ == '__main__':
    main()

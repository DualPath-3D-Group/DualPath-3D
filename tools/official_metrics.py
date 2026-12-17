#!/usr/bin/env python3
"""按 3DTeethSeg'22 官方定义复算 TLA / TIR / TSA（+ 实例精确率 TIP）。

官方定义（Teeth3DS+ / 3DTeethSeg'22 挑战赛）：
  TLA  Teeth Localization Accuracy：GT 每颗牙质心到最近预测牙质心的欧氏距离，
       除以该 GT 牙尺寸（本实现取 GT 牙顶点包围盒对角线）；缺预测按 5 倍尺寸罚。
       榜单给的是 exp(-TLA)，越大越好。
  TIR  Teeth Identification Rate：最近预测牙质心落在 ½ GT 牙尺寸内、且 FDI 相同的 GT 牙占比。
  TSA  Teeth Segmentation Accuracy：牙实例级平均 F1；实例按空间重合匹配（IoU>=0.5），
       不要求 FDI 相同；漏牙与 IoU<0.5 的实例记 0 分。
  TIP  （本仓库补充）匹配上的预测实例 / 全部预测实例，用来看过分割。

用法：
  python tools/official_metrics.py --gt data/processed --pred results/mask_inst --out official_metrics.json
不给 --out 则只打印。
"""
import argparse, glob, json, os
import numpy as np
from scipy.spatial import cKDTree


def inst_info(v, inst, lab):
    cen, size, fdi = {}, {}, {}
    for i in np.unique(inst):
        if i == 0:
            continue
        w = v[inst == i]
        cen[int(i)] = w.mean(0)
        size[int(i)] = float(np.linalg.norm(w.max(0) - w.min(0)))
        vals, cnt = np.unique(lab[inst == i], return_counts=True)
        fdi[int(i)] = int(vals[cnt.argmax()])
    return cen, size, fdi


def run(gt_dir, pred_dir):
    rows, tot = [], dict(gt=0, tir=0, tla=0.0, f1=0.0, pred=0, matched=0)
    for f in sorted(glob.glob(os.path.join(pred_dir, '*_inst.npz'))):
        pid = os.path.basename(f).replace('_inst.npz', '')
        gp = os.path.join(gt_dir, pid + '.npz')
        if not os.path.exists(gp):
            continue
        g = np.load(gp, allow_pickle=True); p = np.load(f, allow_pickle=True)
        v = np.asarray(g['vertices'], float)
        gl = np.asarray(g['labels']).reshape(-1); gi = np.asarray(g['instances']).reshape(-1)
        pl = np.asarray(p['labels']).reshape(-1); pi = np.asarray(p['instances']).reshape(-1)
        if len(gl) != len(pl):
            print('skip (vertex count mismatch):', pid); continue
        gcen, gsize, gfdi = inst_info(v, gi, gl)
        pcen, _, pfdi = inst_info(v, pi, pl)
        keys = list(pcen.keys())
        tree = cKDTree(np.array([pcen[k] for k in keys])) if keys else None
        tir, tla, f1, nmatch = 0, 0.0, 0.0, 0
        pmask = {k: (pi == k) for k in keys}
        for gid, c in gcen.items():
            size = gsize[gid]
            if tree is None:
                tla += 5.0
                continue
            d, idx = tree.query(c)
            nn = keys[idx]
            tla += d / size
            if d < 0.5 * size and pfdi[nn] == gfdi[gid]:
                tir += 1
            gm = (gi == gid); best = 0.0
            for k in keys:
                pm = pmask[k]; inter = int((gm & pm).sum())
                if inter == 0:
                    continue
                iou = inter / (gm.sum() + pm.sum() - inter)
                if iou >= 0.5:
                    prec = inter / pm.sum(); rec = inter / gm.sum()
                    best = max(best, 2 * prec * rec / (prec + rec))
            f1 += best
            nmatch += int(best > 0)
        n = len(gcen)
        rows.append(dict(pid=pid, n_gt=n, TIR=round(tir / n, 4), TLA=round(tla / n, 4),
                         TSA=round(f1 / n, 4), n_pred=len(keys), n_matched=nmatch))
        tot['gt'] += n; tot['tir'] += tir; tot['tla'] += tla; tot['f1'] += f1
        tot['pred'] += len(keys); tot['matched'] += nmatch
    s = dict(n_gt=tot['gt'], TIR=round(tot['tir'] / tot['gt'], 6),
             TLA=round(tot['tla'] / tot['gt'], 6), TSA=round(tot['f1'] / tot['gt'], 6),
             n_pred=tot['pred'], n_matched=tot['matched'],
             TIP=round(tot['matched'] / max(1, tot['pred']), 6),
             exp_neg_TLA=round(float(np.exp(-tot['tla'] / tot['gt'])), 6))
    return dict(summary=s, per_case=rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', default='data/processed')
    ap.add_argument('--pred', default='results/mask_inst')
    ap.add_argument('--out')
    a = ap.parse_args()
    res = run(a.gt, a.pred)
    print(json.dumps(res['summary'], indent=1))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=0)
        print('wrote', a.out)

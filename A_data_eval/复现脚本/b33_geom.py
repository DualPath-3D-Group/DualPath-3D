# -*- coding: utf-8 -*-
"""B33 的逐点输出 + 几何重编号（弧长顺序 + 缺牙跳位）。

只看几何、不看 GT：侧别用质心的 x 符号，牙位用「离中线距离」排序，
相邻间距超过中位间距 1.55 倍就跳一个号（与 C 的 adjacency_number 同族规则）。
"""
import json, os, sys
import numpy as np

ROOT = r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包'
B33 = r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\B\DualPath3D\results\mask_fast'
sys.path.insert(0, ROOT)
from dp3d.eval import metrics as M

pids = list(json.load(open(os.path.join(ROOT, 'data', 'splits', 'patient_split.json')))['frozen_test'])
GAPF, PMAX = 1.55, 8


def renumber(verts, inst, jaw, gapf=GAPF, pmax=PMAX):
    """返回新的 labels。"""
    labs = np.zeros(len(inst), dtype=np.int32)
    ids = [k for k in np.unique(inst) if k != 0]
    if not ids:
        return labs
    cen = np.array([verts[inst == k].mean(axis=0) for k in ids])
    x = cen[:, 0]
    mid = float(np.median(x))
    base_q = 1 if jaw == 'upper' else 3
    out = {}
    for sg, sgn in ((1, 1.0), (-1, -1.0)):
        sel = [i for i in range(len(ids)) if (x[i] - mid) * sgn > 0]
        if not sel:
            continue
        order = sorted(sel, key=lambda i: abs(x[i] - mid))
        us = np.array([abs(x[i] - mid) for i in order])
        d = np.diff(us)
        med = float(np.median(d)) if d.size else 0.0
        p = 1
        for j, i in enumerate(order):
            if j > 0 and med > 0:
                gap = int(round(d[j - 1] / med))
                p += max(1, min(gap, 2))
            out[ids[i]] = min(p, pmax)
            p = out[ids[i]] + 1
        q = base_q + (0 if sg > 0 else 1)
        for i in order:
            labs[inst == ids[i]] = q * 10 + out[ids[i]]
    # 上面按 sg 号；q 映射: 上颌右侧=1(患者右)，下颌右侧=4
    return labs


rows = []
for pid in pids:
    f = os.path.join(B33, pid + '_mask.npz')
    if not os.path.exists(f):
        continue
    gt = np.load(os.path.join(ROOT, 'data', 'processed', pid + '.npz'))
    b = np.load(f)
    gtl, gti, vt = gt['labels'], gt['instances'], gt['vertices']
    jaw = 'upper' if pid.endswith('upper') else 'lower'
    for tag, pl in (('B33_alone', b['labels']),
                    ('B33_geom', renumber(vt, b['instances'], jaw))):
        r = M.per_case_metrics(vt, pl, b['instances'], gtl, gti)
        rows.append(dict(cfg=tag, pid=pid, dice=r['dice_macro'], hit=r['n_hit'], ngt=r['n_gt_teeth'], hd95=r['hd95_mm']))

lines = ['%-12s %10s %9s %8s' % ('config', 'dice_macro', 'hit/gt', 'hd95')]
for c in ['B33_alone', 'B33_geom']:
    sub = [r for r in rows if r['cfg'] == c]
    dm = float(np.mean([r['dice'] for r in sub])); hit = sum(r['hit'] for r in sub); ngt = sum(r['ngt'] for r in sub)
    hd = float(np.mean([r['hd95'] for r in sub if r['hd95'] is not None]))
    lines.append('%-12s %10.4f %9s %8.3f' % (c, dm, '%d/%d' % (hit, ngt), hd))
open(r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\b33_geom.txt', 'w', encoding='utf-8').write('\n'.join(lines))
print('done')

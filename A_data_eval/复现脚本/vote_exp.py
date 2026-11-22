# -*- coding: utf-8 -*-
"""编号域融合实验：D 的几何实例 + B 的 33 类逐顶点输出。

变体
----
base       : D 现有 labels（几何编号）
Bonly      : B 的 33 类 labels + B 的 instances（B 单路，口径校验）
vote@thr   : 每个 D 实例取 B 的 FDI 多数票，票占比 >= thr 才覆盖
vote+ext   : 同上，且对"不属于任何 D 实例"的顶点，用 B 的 FDI/instance 补进来（扩展覆盖）
"""
import json, os, sys
import numpy as np

ROOT = r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包'
sys.path.insert(0, ROOT)
from dp3d.eval import metrics as M

pids = list(json.load(open(os.path.join(ROOT, 'data', 'splits', 'patient_split.json')))['frozen_test'])
Bdir = r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\B\DualPath3D\results\mask'
THRS = [0.4, 0.5, 0.6, 0.7, 0.8]


def vote_labels(d_inst, b_lab, b_inst, thr, extend):
    """返回 (labels, instances)。"""
    lab = np.zeros_like(b_lab)
    ins = np.zeros_like(d_inst)
    nxt = int(d_inst.max()) + 1
    for k in np.unique(d_inst):
        if k == 0:
            continue
        sel = d_inst == k
        vals = b_lab[sel]
        vals = vals[vals != 0]
        if vals.size == 0:
            ins[sel] = k
            continue
        u, c = np.unique(vals, return_counts=True)
        top = int(u[int(np.argmax(c))])
        share = float(c.max()) / float(vals.size)
        if share >= thr:
            lab[sel] = top
        ins[sel] = k
    if extend:
        rest = (d_inst == 0) & (b_lab != 0) & (b_inst != 0)
        if rest.any():
            lab[rest] = b_lab[rest]
            for bid in np.unique(b_inst[rest]):
                m = rest & (b_inst == bid)
                ins[m] = nxt
                nxt += 1
    return lab, ins


rows = []
percase = {}
for pid in pids:
    gt = np.load(os.path.join(ROOT, 'data', 'processed', pid + '.npz'))
    d = np.load(os.path.join(ROOT, 'results', 'mask_inst', pid + '_inst.npz'))
    b = np.load(os.path.join(Bdir, pid + '_mask.npz'))
    gtl, gti, vt = gt['labels'], gt['instances'], gt['vertices']
    d_lab, d_inst = d['labels'], d['instances']
    b_lab, b_inst = b['labels'], b['instances']

    def rec(tag, pl, pi):
        r = M.per_case_metrics(vt, pl, pi, gtl, gti)
        rows.append(dict(cfg=tag, pid=pid, dice=r['dice_macro'], hit=r['n_hit'],
                         ngt=r['n_gt_teeth'], hd95=r['hd95_mm']))
        return r

    rec('base', d_lab, d_inst)
    rec('Bonly', b_lab, b_inst)
    percase[pid] = dict(gt_teeth=int((np.unique(gtl) > 0).sum()),
                        d_teeth=int((np.unique(d_lab) > 0).sum()),
                        b_teeth=int((np.unique(b_lab) > 0).sum()),
                        outside_mask=int(((d_inst == 0) & (gtl > 0)).sum()))
    for thr in THRS:
        for ext in (0, 1):
            pl, pi = vote_labels(d_inst, b_lab, b_inst, thr, ext)
            rec('vote%.1f%s' % (thr, '+ext' if ext else ''), pl, pi)

cfg_names = sorted({r['cfg'] for r in rows})
lines = []
lines.append('%-16s %10s %10s %8s %10s' % ('config', 'dice_macro', 'hit/gt', 'recall', 'hd95'))
summary = {}
for c in cfg_names:
    sub = [r for r in rows if r['cfg'] == c]
    dm = float(np.mean([r['dice'] for r in sub]))
    hit = sum(r['hit'] for r in sub)
    ngt = sum(r['ngt'] for r in sub)
    hd = float(np.mean([r['hd95'] for r in sub if r['hd95'] is not None]))
    summary[c] = dict(dice=dm, hit=hit, ngt=ngt, recall=hit / ngt, hd95=hd)
    lines.append('%-16s %10.4f %10s %8.4f %10.3f' % (c, dm, '%d/%d' % (hit, ngt), hit / ngt, hd))

lines.append('')
lines.append('单例覆盖统计（gt / D / B 的牙位数，以及 GT 有牙但落在 D 掩膜外的顶点数）')
for pid, v in percase.items():
    lines.append('  %-16s gt=%2d D=%2d B=%2d outside_mask=%d' % (pid, v['gt_teeth'], v['d_teeth'], v['b_teeth'], v['outside_mask']))

open(os.path.join(r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work', 'vote_result.txt'), 'w', encoding='utf-8').write('\n'.join(lines))
json.dump(dict(summary=summary, percase=percase, rows=rows),
          open(os.path.join(r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work', 'vote_result.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done')

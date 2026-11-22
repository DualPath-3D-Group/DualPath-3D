# -*- coding: utf-8 -*-
"""用刚跑出来的 B 33 类输出做对照：B33 单路 / B33 投票进 D 实例 / D 现状。"""
import json, os, sys
import numpy as np

ROOT = r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包'
B33 = r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\B\DualPath3D\results\mask_fast'
sys.path.insert(0, ROOT)
from dp3d.eval import metrics as M

pids = list(json.load(open(os.path.join(ROOT, 'data', 'splits', 'patient_split.json')))['frozen_test'])
THRS = [0.5, 0.6, 0.7, 0.8]
rows = []
missing = []
for pid in pids:
    f = os.path.join(B33, pid + '_mask.npz')
    if not os.path.exists(f):
        missing.append(pid)
        continue
    gt = np.load(os.path.join(ROOT, 'data', 'processed', pid + '.npz'))
    d = np.load(os.path.join(ROOT, 'results', 'mask_inst', pid + '_inst.npz'))
    b = np.load(f)
    gtl, gti, vt = gt['labels'], gt['instances'], gt['vertices']
    d_lab, d_inst = d['labels'], d['instances']
    b_lab, b_inst = b['labels'], b['instances']

    def rec(tag, pl, pi):
        r = M.per_case_metrics(vt, pl, pi, gtl, gti)
        rows.append(dict(cfg=tag, pid=pid, dice=r['dice_macro'], hit=r['n_hit'], ngt=r['n_gt_teeth'], hd95=r['hd95_mm']))

    rec('D_base', d_lab, d_inst)
    rec('B33_alone', b_lab, b_inst)
    for thr in THRS:
        lab = d_lab.copy(); ins = d_inst.copy(); nchg = 0
        for k in np.unique(d_inst):
            if k == 0:
                continue
            vals = b_lab[d_inst == k]; vals = vals[vals != 0]
            if vals.size == 0:
                continue
            u, c = np.unique(vals, return_counts=True)
            top = int(u[int(np.argmax(c))]); share = c.max() / vals.size
            if share >= thr:
                lab[d_inst == k] = top; nchg += 1
        rec('B33vote%.1f' % thr, lab, ins)

lines = ['%-14s %10s %9s %8s %8s' % ('config', 'dice_macro', 'hit/gt', 'recall', 'hd95')]
summary = {}
for c in ['D_base', 'B33_alone'] + ['B33vote%.1f' % t for t in THRS]:
    sub = [r for r in rows if r['cfg'] == c]
    if not sub:
        continue
    dm = float(np.mean([r['dice'] for r in sub])); hit = sum(r['hit'] for r in sub); ngt = sum(r['ngt'] for r in sub)
    hd = float(np.mean([r['hd95'] for r in sub if r['hd95'] is not None]))
    summary[c] = dict(dice=round(dm, 6), hit=hit, ngt=ngt, recall=round(hit / ngt, 6), hd95=round(hd, 3), n=len(sub))
    lines.append('%-14s %10.4f %9s %8.4f %8.3f' % (c, dm, '%d/%d' % (hit, ngt), hit / ngt, hd))
lines.append('')
lines.append('B33 缺失病例: %s' % (missing if missing else '无'))
lines.append('B33 单例明细（前 8）:')
for r in [x for x in rows if x['cfg'] == 'B33_alone'][:8]:
    lines.append('  %-16s dice=%.4f hit=%d/%d hd95=%s' % (r['pid'], r['dice'], r['hit'], r['ngt'], r['hd95']))
open(r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\b33_result.txt', 'w', encoding='utf-8').write('\n'.join(lines))
json.dump(dict(summary=summary, rows=rows), open(r'C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\b33_result.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('done')

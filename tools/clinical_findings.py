#!/usr/bin/env python3
"""牙列完整性 / 邻接状态清单（临床所见口径）。

输入真值网格与逐牙标签，输出每例：
  absent        1–7 号牙位里真值标注中没有的牙位（可能缺牙/未萌/未扫描/未标注）
  eight         8 号牙位是否缺失（本数据集 18/28/38/48 从未出现）
  supernumerary 同名多生牙（同一 FDI 有多个实例）
  contact/open  相邻牙网格最小间距 <0.2 mm / >1.6 mm 的邻接点
  worst         最宽的三处邻接
这些是几何与标注事实，不构成诊断。配合 arch_gaps.py 的 gaps 使用。

用法：python tools/clinical_findings.py --gt data/processed --arch arch.json --out clinical.json
"""
import argparse, glob, collections, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', default='data/processed')
    ap.add_argument('--arch', default='arch.json', help='arch_gaps.py 的输出；没有则跳过邻接统计')
    ap.add_argument('--out', default='clinical.json')
    a = ap.parse_args()
    arch = json.load(open(a.arch)) if os.path.exists(a.arch) else {}
    res = {}
    for f in sorted(glob.glob(os.path.join(a.gt, '*.npz'))):
        pid = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        lab = np.asarray(z['labels']).reshape(-1)
        inst = np.asarray(z['instances']).reshape(-1)
        qs = (1, 2) if pid.endswith('upper') else (3, 4)
        present = sorted(int(x) for x in np.unique(lab) if x > 0)
        absent = [q * 10 + i for q in qs for i in range(1, 8) if q * 10 + i not in present]
        eight = [q * 10 + 8 for q in qs if q * 10 + 8 not in present]
        cnt = collections.Counter()
        for u in [x for x in np.unique(inst) if x > 0]:
            l = lab[inst == u]; l = l[l > 0]
            if len(l):
                cnt[collections.Counter(l.tolist()).most_common(1)[0][0]] += 1
        sup = sorted(k for k, v in cnt.items() if v > 1)
        gaps = (arch.get(pid) or {}).get('gaps') or {}
        res[pid] = dict(upper=pid.endswith('upper'), present=present, absent=absent, eight=eight,
                        supernumerary=sup, n_teeth=len(present), gap_n=len(gaps),
                        contact=[k for k, v in gaps.items() if v < 0.2],
                        open=[k for k, v in gaps.items() if v > 1.6],
                        worst=[list(x) for x in sorted(gaps.items(), key=lambda kv: -kv[1])[:3]],
                        median_gap=round(float(np.median(list(gaps.values()))), 2) if gaps else None)
    tot = len(res)
    miss = collections.Counter(f for v in res.values() for f in v['absent'])
    out = dict(per_case=res, summary=dict(
        n=tot, cases_with_absent=sum(1 for v in res.values() if v['absent']),
        mean_absent=round(sum(len(v['absent']) for v in res.values()) / tot, 2),
        top_absent=[[k, c] for k, c in miss.most_common(6)],
        contact_n=sum(len(v['contact']) for v in res.values()),
        open_n=sum(len(v['open']) for v in res.values()),
        gap_n=sum(v['gap_n'] for v in res.values()),
        n_teeth_mean=round(sum(v['n_teeth'] for v in res.values()) / tot, 2)))
    json.dump(out, open(a.out, 'w'), ensure_ascii=False, separators=(',', ':'))
    print(f'{tot} cases → {a.out}; 有未见牙位的例数 {out["summary"]["cases_with_absent"]}')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""牙弓排列与邻牙间距。

从真值网格的逐牙标签出发：
1) 每个象限从最靠中线（FDI 个位最小）的牙开始，按质心最近邻串成链；
2) 顺序按牙位图上习惯排：右上 18→11 | 21→28（下颌 48→41 | 31→38）；
3) 相邻两颗牙的“邻牙间距”取两片顶点云的最小距离（网格最小间距，不是理想邻接）。
另外给出左右同名牙质心间距（中切牙间宽 / 尖牙间宽 / 第一磨牙间宽）。

用法：python tools/arch_gaps.py --gt data/processed --out arch.json
"""
import argparse, glob, json, os
import numpy as np
from scipy.spatial import cKDTree


def chain(cen, fdis, quad):
    q = sorted(fd for fd in fdis if fd // 10 == quad)
    if not q:
        return []
    cur, rest, out = q[0], q[1:], [q[0]]
    while rest:
        nxt = min(rest, key=lambda fd: np.linalg.norm(cen[fd] - cen[cur]))
        out.append(nxt); rest.remove(nxt); cur = nxt
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gt', default='data/processed')
    ap.add_argument('--out', default='arch.json')
    a = ap.parse_args()
    res = {}
    for f in sorted(glob.glob(os.path.join(a.gt, '*.npz'))):
        pid = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        v = np.asarray(z['vertices'], float); lab = np.asarray(z['labels']).reshape(-1)
        fdis = [int(x) for x in np.unique(lab) if x > 0]
        cen = {fd: v[lab == fd].mean(0) for fd in fdis}
        trees = {fd: cKDTree(v[lab == fd]) for fd in fdis}
        c1, c2, c3, c4 = (chain(cen, fdis, q) for q in (1, 2, 3, 4))
        seq = (c1[::-1] + c2) if pid.endswith('upper') else (c4[::-1] + c3)
        gaps = {}
        for ch in (c1, c2, c3, c4):
            for x, y in zip(ch, ch[1:]):
                gaps[f'{min(x, y)}-{max(x, y)}'] = round(float(trees[y].query(v[lab == x])[0].min()), 2)
        widths = {}
        for x, y, name in ((13, 23, '尖牙间宽'), (16, 26, '第一磨牙间宽'), (11, 21, '中切牙间宽')):
            if x in cen and y in cen:
                widths[name] = round(float(np.linalg.norm(cen[x] - cen[y])), 2)
        res[pid] = dict(seq=seq, cen={str(k): [round(float(t), 2) for t in w] for k, w in cen.items()},
                        gaps=gaps, widths=widths)
    json.dump(res, open(a.out, 'w'), separators=(',', ':'))
    print(f'{len(res)} cases → {a.out}')


if __name__ == '__main__':
    main()

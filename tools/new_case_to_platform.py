#!/usr/bin/env python3
"""把一个新病例（口扫网格 + 可选预测）导出为平台可直接拖入的 JSON。

用法：
  python tools/new_case_to_platform.py --npz data/processed/<pid>.npz \
      --pred results/mask_inst/<pid>_inst.npz --out 新病例_<pid>.json

--npz   : 与 data/processed 同格式（vertices/faces/labels/instances）
--pred  : 与 results/mask_inst 同格式（labels/instances）；不给则只导入网格，无预测
页面打开「三维查看 → 导入新病例」，选中该 JSON 即可：网格立刻可看，且页内复算
Macro Dice / Micro / 命中 / HD95（顶点近似），与这里给出的 Python 参考值对照。
"""
import argparse, base64, json
import numpy as np


def b64(a: np.ndarray) -> str:
    return base64.b64encode(a.tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--npz', required=True)
    ap.add_argument('--pred')
    ap.add_argument('--pid')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    g = np.load(a.npz, allow_pickle=True)
    v = np.asarray(g['vertices'], dtype=np.float32)
    f = np.asarray(g['faces'], dtype=np.uint32).reshape(-1)
    gl = np.asarray(g['labels']).reshape(-1).astype(np.int16)
    pid = a.pid or a.npz.split('/')[-1].replace('.npz', '')

    if a.pred:
        p = np.load(a.pred, allow_pickle=True)
        pl = np.asarray(p['labels']).reshape(-1).astype(np.int16)
        assert len(pl) == len(gl), '预测与网格顶点数不一致'
    else:
        pl = np.zeros_like(gl)

    scale = 0.02
    vi = np.round(v / scale).astype(np.int16)

    def dice_rows():
        rows, hit, s = [], 0, 0.0
        for fdi in sorted(set(int(x) for x in gl if x > 0)):
            ng = int((gl == fdi).sum()); np_ = int((pl == fdi).sum())
            ov = int(((gl == fdi) & (pl == fdi)).sum())
            d = 2 * ov / (ng + np_) if (ng + np_) else 0.0
            rows.append(dict(fdi=fdi, ng=ng, np=np_, ov=ov, dice=round(d, 4)))
            s += d
            u = ng + np_ - ov
            if u > 0 and ov / u >= 0.5:
                hit += 1
        return rows, hit, (s / len(rows) if rows else 0.0)

    rows, hit, macro = dice_rows()
    tp = int(((gl > 0) & (pl > 0) & (gl == pl)).sum())
    fp = int(((pl > 0) & (gl != pl)).sum())
    fn = int(((gl > 0) & (pl != gl)).sum())
    micro = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    gt_pts, pr_pts = v[gl > 0], v[pl > 0]
    def p95(A, B):
        if len(A) == 0 or len(B) == 0:
            return 0.0
        d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)).min(1)
        return float(np.percentile(d, 95))
    hd = max(p95(gt_pts, pr_pts), p95(pr_pts, gt_pts))

    obj = dict(pid=pid, nv=int(len(v)), nf=int(len(f) // 3), vscale=scale,
               v=b64(vi), f=b64(f.astype(np.uint16) if f.max() < 65535 else f),
               gt=b64(gl), seed=b64(pl),
               ref=dict(dice_macro=round(macro, 6), dice_micro=round(micro, 6),
                        n_hit=hit, n_gt_teeth=len(rows), hd95_mm=round(hd, 4)),
               teeth=rows)
    with open(a.out, 'w', encoding='utf-8') as fh:
        json.dump(obj, fh, ensure_ascii=False, separators=(',', ':'))
    print(f'wrote {a.out}  macro={macro:.4f} hit={hit}/{len(rows)} hd95={hd:.2f}mm '
          f'({(len(obj["v"]))//1024} KB 内联)')


if __name__ == '__main__':
    main()

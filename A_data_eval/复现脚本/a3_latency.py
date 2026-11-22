# -*- coding: utf-8 -*-
"""A3：把四个在飘的耗时数字从原始文件里挖出来，并说明各自口径"""
import json, os
D = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
C2 = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\C2\DualPath3D__C\results"
B = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\B\DualPath3D\results"


def dump(tag, p):
    print("\n" + "=" * 70)
    print(tag, "->", os.path.basename(p))
    if not os.path.exists(p):
        print("  文件不存在")
        return
    j = json.load(open(p, encoding="utf-8"))
    def walk(o, pre=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, pre + k + ".")
        elif isinstance(o, list):
            print(f"   {pre[:-1]:36s} = list[{len(o)}]")
            if o and isinstance(o[0], dict):
                print(f"      first item keys: {list(o[0].keys())[:12]}")
        else:
            if any(s in pre for s in ["lat", "time", "elapsed", "second", "cost", "ms", "bench"]):
                print(f"   {pre[:-1]:36s} = {o}")
    walk(j)
    # 顶层标量全打
    print("  ---- 顶层标量 ----")
    for k, v in j.items():
        if isinstance(v, (int, float, str)):
            print(f"   {k:34s} = {v}")


dump("D 融合", os.path.join(D, "results", "metrics.json"))
dump("C 新版 frozen", os.path.join(C2, "metrics_frozen_test.json"))
dump("C 新版 val", os.path.join(C2, "metrics_val.json"))
dump("B 33类 frozen", os.path.join(B, "metrics_fast.json"))
dump("B 2类 frozen", os.path.join(B, "metrics_fast_binary.json"))

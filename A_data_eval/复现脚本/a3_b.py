# -*- coding: utf-8 -*-
import json, os, statistics as st
D = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\D\DualPath3D_D_交付包"
C2 = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\C2\DualPath3D__C\results"
B = r"C:\Users\96484\Doubao\chats\2026-10-12\new-chat-2\_work\B\DualPath3D\results"

for tag, p in [("B33", os.path.join(B, "metrics_fast.json")),
               ("B2", os.path.join(B, "metrics_fast_binary.json"))]:
    j = json.load(open(p, encoding="utf-8"))
    print("\n===", tag, "===")
    for r in j.get("results", []):
        print(f"  {r.get('metric'):22s} = {r.get('value')} {r.get('unit','')}  (std={r.get('std')}, n={r.get('n')})")
    pcs = j.get("per_case", [])
    lat = [c.get("latency_s") for c in pcs if isinstance(c.get("latency_s"), (int, float))]
    if lat:
        print(f"  per_case latency: mean={sum(lat)/len(lat):.6f} median={st.median(lat):.6f} max={max(lat):.6f} n={len(lat)}")

j = json.load(open(os.path.join(C2, "metrics_frozen_test.json"), encoding="utf-8"))
print("\n=== C frozen per_case latency ===")
lat = [c.get("latency_s") for c in j["per_case"] if isinstance(c.get("latency_s"), (int, float))]
print(f"  mean={sum(lat)/len(lat):.6f} total={sum(lat):.4f} n={len(lat)}")

j = json.load(open(os.path.join(D, "results", "metrics.json"), encoding="utf-8"))
print("\n=== D per_case 是否带 latency ===")
print("  keys:", list(j["per_case"][0].keys()))
print("  metrics.json 顶层 latency_s_mean =", j["latency_s_mean"], " elapsed_s =", j["elapsed_s"])

# case_json 里 C 的单例耗时（stage2 侧）
cj = os.path.join(D, "results", "case_json")
names = sorted(os.listdir(cj))[:3]
for f in names:
    d = json.load(open(os.path.join(cj, f), encoding="utf-8"))
    print(f"  {f}: latency_s={d.get('latency_s')} n_teeth={d.get('n_teeth')}")

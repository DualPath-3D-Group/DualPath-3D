import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=Path('results/real')
rt={r['pid']:r['bad_ratio'] for r in json.load(open(R/'chain_route_per_case.json'))}
of=json.load(open(R/'chain_official_per_case.json'))
m={r['pid']:r for r in of if r['scheme']=='MRF(official)'}; e={r['pid']:r for r in of if r['scheme']=='E6=MRF+cut'}
taus=[round(x,2) for x in np.arange(0.60,0.97,0.02)]
M=[];H=[];MI=[];TO=[]
for t in taus:
    L=[m[p] if rt[p]>t else e[p] for p in m]
    M.append(np.mean([x['macro'] for x in L])); MI.append(np.mean([x['micro'] for x in L]))
    H.append(sum(x['hit_fdi'] for x in L)); TO.append(sum(1 for p in m if rt[p]>t))
fig, ax = plt.subplots(1,2, figsize=(11,3.5))
ax[0].plot(taus, M, 'o-', color="#E45756", label="Macro Dice")
ax[0].axhline(0.757756, ls='--', color="#4C78A8", label="MRF alone 0.7578")
ax[0].axhline(0.765313, ls=':', color="gray", label="E6 no routing 0.7653")
ax[0].set_xlabel("routing threshold tau (bad-prob ratio)"); ax[0].set_ylabel("Macro Dice")
ax[0].legend(fontsize=8); ax[0].grid(ls=':',alpha=.4); ax[0].set_title("Macro vs tau")
ax[1].plot(taus, H, 's-', color="#2E7D32", label="FDI-consistent hits /311")
ax[1].axhline(251, ls='--', color="#4C78A8", label="MRF alone 251")
ax[1].axhline(249, ls=':', color="gray", label="E6 no routing 249")
ax[1].set_xlabel("routing threshold tau"); ax[1].set_ylabel("hits")
ax[1].legend(fontsize=8); ax[1].grid(ls=':',alpha=.4); ax[1].set_title("Number-consistent hits vs tau")
for t in (0.82,0.84):
    for a in ax: a.axvline(t, color="#F58518", alpha=.5, lw=1)
plt.tight_layout(); plt.savefig(R/'fig_route_tau.png', dpi=170)
print('ok')

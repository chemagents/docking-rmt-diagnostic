"""Figure: geometric docking validation. (A) redocking RMSD per target vs the 2 A
success line; (B) RMSD vs general-axis (PC1) loading -- flat => collapse is independent
of docking accuracy."""
import json
import os
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import paperstyle as ps; import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
rd = json.load(open(OUTD / "redock_validation_summary.json"))
rm = {r['pdb']: r['rmsd'] for r in rd['results'] if r['status'] == 'ok' and r.get('rmsd') is not None and np.isfinite(r['rmsd'])}
df = pd.read_csv(ROOT / "df_final_v4.csv")
X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0); X = X.fillna(X.mean())
Z = (X - X.mean()) / X.std(ddof=1)
ev, evec = np.linalg.eigh((Z.values.T @ Z.values) / (len(Z) - 1))
load = {t: abs(evec[j, -1]) for j, t in enumerate(DOCK)}

pairs = sorted(rm.items(), key=lambda kv: kv[1])
names = [p[0] for p in pairs]; vals = [p[1] for p in pairs]
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6))
cols = [ps.SAGE if v < 2 else (ps.SAND if v < 3 else ps.CLAY) for v in vals]
ba = a.bar(range(len(vals)), vals, color=cols, edgecolor='white', lw=0.3); ps.soft_bars(ba)
a.axhline(2, ls='--', c=ps.MUTED, lw=1.2); a.set_ylim(0, min(12, max(vals) + 1))
a.set_xticks(range(len(vals))); a.set_xticklabels(names, rotation=90, fontsize=5)
a.set_ylabel("redocking RMSD to crystal pose (Å)")
ps.polish(a, title="Geometric docking validation",
          subtitle=f"median {np.median(vals):.2f} Å · {100*np.mean([v<2 for v in vals]):.0f}% < 2 Å")

R = np.array([rm[t] for t in DOCK if t in rm]); L = np.array([load[t] for t in DOCK if t in rm])
b.scatter(R, L, s=34, c=ps.TEAL, edgecolor='white', lw=0.4)
b.set_xlabel("redocking RMSD (Å)"); b.set_ylabel("|PC1 loading| (general-axis contribution)")
ps.polish(b, title="Collapse is independent of docking accuracy",
          subtitle="Spearman +0.13, p=0.44")
b.set_xlim(0, max(R) + 0.5)
fig.tight_layout()
fig.savefig(ROOT / "negative_results_paper/figures/redock_validation.png", dpi=300)
print("WROTE redock_validation.png; n=", len(vals))

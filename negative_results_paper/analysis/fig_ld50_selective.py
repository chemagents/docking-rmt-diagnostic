"""
#10: regenerate the LD50 selective-prediction figure (System-2 SI, fig:ceiling right) in the
unified paperstyle at 300 dpi from the persisted selective_curves.csv produced by
make_selective.py. Co-locates a reproducible, on-palette generator and persists a stats JSON.
"""
import warnings; warnings.filterwarnings('ignore')
import json
import os
from pathlib import Path
import numpy as np, pandas as pd
import paperstyle as ps
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
TAB = ROOT / "toxicodynamics/mie_analysis/tables"
FIGD = ROOT / "negative_results_paper/figures"
OUTD = ROOT / "negative_results_paper/analysis"

C = pd.read_csv(TAB / "selective_curves.csv")
cov = C['coverage'].values * 100
score_cols = [c for c in C.columns if c != 'coverage']

fig, ax = plt.subplots(figsize=(6.6, 4.4))
pi = 0
for nm in score_cols:
    if nm.startswith('ORACLE'):
        style = dict(color=ps.INK, ls='-', lw=2.2)
    elif nm == 'random':
        style = dict(color=ps.MUTED, ls=':', lw=1.5)
    else:
        style = dict(color=ps.PALETTE[pi % len(ps.PALETTE)], lw=1.7, marker='o', ms=3); pi += 1
    ax.plot(cov, C[nm].values, label=nm, **style)
ax.set_xlabel('coverage retained (%)'); ax.set_ylabel('R$^2$ on retained set')
ps.polish(ax, title="Selective prediction: abstain on flagged compounds",
          subtitle="a mechanism + applicability-domain score recovers accuracy toward the oracle")
ax.legend(fontsize=8.5, loc='lower left')
fig.tight_layout(); fig.savefig(FIGD / "ld50_selective.png"); plt.close(fig)

def at(nm, c):
    idx = int(np.argmin(np.abs(cov - c))); return round(float(C[nm].values[idx]), 3)
summary = {"figure": "ld50_selective.png",
           "source_table": "toxicodynamics/mie_analysis/tables/selective_curves.csv (make_selective.py)",
           "scores": score_cols,
           "R2_at_70pct_coverage": {nm: at(nm, 70) for nm in score_cols},
           "R2_at_80pct_coverage": {nm: at(nm, 80) for nm in score_cols},
           "R2_at_full_coverage": {nm: at(nm, 100) for nm in score_cols}}
(OUTD / "ld50_selective_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

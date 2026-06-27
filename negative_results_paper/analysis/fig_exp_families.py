"""Figure: the experimental affinity panel's leading components are interpretable
target families (what docking flattens). Heatmap of top-6 PC loadings, targets by gene."""
import re
import os
from pathlib import Path
import numpy as np, pandas as pd
import paperstyle as ps
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
ann = pd.read_csv(ROOT / "Activity/admet_rmt_nw_ld50_standalone/data/receptor_panel_annotation_from_article.csv")
g = ann.set_index('panel_col')['gene'].to_dict()
cls = ann.set_index('panel_col')['protein_class'].to_dict()

long = pd.read_csv(OUTD / "chembl_affinity_long.csv")
Mx = long.pivot_table(index='inchikey', columns='pdb', values='pchembl')
dense = Mx[Mx.notna().sum(1) >= 8]
dcols = [c for c in dense.columns if dense[c].notna().sum() >= 30]
dense = dense[dcols].fillna(dense[dcols].median())
Z = (dense - dense.mean()) / (dense.std() + 1e-9)
C = (Z.values.T @ Z.values) / (len(Z) - 1)
ev, evec = np.linalg.eigh(C); o = np.argsort(ev)[::-1]
ev, evec = ev[o], evec[:, o]
K = 6
L = evec[:, :K]
# sign-orient each PC so its largest-|loading| target is positive
for k in range(K):
    if L[np.argmax(np.abs(L[:, k])), k] < 0: L[:, k] *= -1
genes = [g.get(t, t) for t in dcols]
# order targets by which PC they load on most (for block structure)
dom = np.argmax(np.abs(L), 1)
order = np.argsort(dom * 100 - np.max(np.abs(L), 1))
L = L[order]; genes = [genes[i] for i in order]

fig, ax = plt.subplots(figsize=(7.4, 9.5))
im = ax.imshow(L, aspect='auto', cmap=ps.CMAP_DIV, vmin=-0.5, vmax=0.5)
ax.set_xticks(range(K)); ax.set_xticklabels([f"PC{k+1}\n{100*ev[k]/ev.sum():.0f}%" for k in range(K)], fontsize=11)
ax.set_yticks(range(len(genes))); ax.set_yticklabels(genes, fontsize=10)
ax.set_title("Experimental binding: leading axes are\ninterpretable target families",
             loc="left", fontweight="bold", color=ps.INK, fontsize=13, pad=10)
ax.tick_params(length=0, color=ps.HAIR)
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, label="PC loading"); cb.outline.set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "negative_results_paper/figures/experimental_families.png", dpi=300)
print("WROTE experimental_families.png; targets:", len(dcols))

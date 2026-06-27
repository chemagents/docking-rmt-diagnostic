"""
#10: regenerate the LD50 activity-cliffs figure (System-2 SI, fig:ceiling left) in the
unified paperstyle at 300 dpi from the persisted cliff/OOF tables produced by the heavy
make_cliffs.py run (toxicodynamics/mie_analysis/tables). Co-locates a reproducible,
on-palette generator in this repo and persists the headline stats as JSON.
"""
import warnings; warnings.filterwarnings('ignore')
import json
import os
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import paperstyle as ps
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
TAB = ROOT / "toxicodynamics/mie_analysis/tables"
FIGD = ROOT / "negative_results_paper/figures"
OUTD = ROOT / "negative_results_paper/analysis"

Z = np.load(TAB / "oof_preds.npz"); y = Z['y']; oof_fp = Z['oof_fp']; oof_cb = Z['oof_cb']
incliff = np.load(TAB / "incliff_mask.npy")
P = pd.read_csv(TAB / "cliffs.csv")
cl = P[P.cliff]

def r2(yt, yp): return float(1 - ((yt - yp) ** 2).sum() / ((yt - yt.mean()) ** 2).sum())
def pred_dy(oof, sub): return np.abs(oof[sub.i.values] - oof[sub.j.values])

fig, ax = plt.subplots(1, 2, figsize=(9.0, 4.2))
per_model = {}
for k, (nm, oof) in enumerate([('FP', oof_fp), ('ChemBERTa', oof_cb)]):
    pdy = pred_dy(oof, cl)
    ax[k].scatter(cl.dy, pdy, s=11, alpha=0.30, color=ps.TEAL, edgecolor='none')
    lim = float(max(cl.dy.max(), pdy.max()))
    ax[k].plot([0, lim], [0, lim], ls='--', lw=1.4, color=ps.CLAY, label='$y=x$')
    ax[k].set_xlabel('actual $|\\Delta$LD50$|$ (log)')
    ax[k].set_ylabel('predicted $|\\Delta$LD50$|$ (log)')
    comp = float(cl.dy.median() / max(np.median(pdy), 1e-6))
    ps.polish(ax[k], title=f"{nm}: cliffs compressed below $y=x$",
              subtitle=f"model smooths over cliffs (median compression {comp:.1f}$\\times$)")
    ax[k].legend(loc='upper left')
    per_model[nm] = {"actual_dy_median": round(float(cl.dy.median()), 3),
                     "pred_dy_median": round(float(np.median(pdy)), 3),
                     "compression_x": round(comp, 2),
                     "spearman_pred_vs_actual": round(float(stats.spearmanr(pdy, cl.dy).correlation), 3)}
fig.tight_layout(); fig.savefig(FIGD / "ld50_cliffs.png"); plt.close(fig)

summary = {"figure": "ld50_cliffs.png",
           "source_tables": "toxicodynamics/mie_analysis/tables/{oof_preds.npz,cliffs.csv,incliff_mask.npy} (make_cliffs.py)",
           "n_cliff_pairs_shown": int(cl.cliff.sum()),
           "cliff_def": "Tanimoto>=0.85 and |dLD50|>=1 log unit",
           "compounds_in_cliff": int(incliff.sum()),
           "compounds_in_cliff_pct": round(float(incliff.mean() * 100), 2),
           "oof_R2": {"FP": round(r2(y, oof_fp), 3), "ChemBERTa": round(r2(y, oof_cb), 3)},
           "per_model": per_model}
(OUTD / "ld50_cliffs_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

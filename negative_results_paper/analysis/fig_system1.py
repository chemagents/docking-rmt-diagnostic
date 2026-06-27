"""Regenerate the four System-1 (pesticide) figures in the unified paper style:
 1 pest_rte_mp_spectrum  - eigenvalue spectrum of the 390-RTE corr matrix vs MP band
 2 pest_rte_eigenmodes   - top signal modes are target(protein)-localized
 3 pest_residue_only     - residue docking alone AUC vs structure
 4 pest_negative_control - denoised-RTE increment over structure <=0 across configs
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
import paperstyle as ps
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors
from rdkit.Chem import Descriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
FIGD = ROOT / "negative_results_paper/figures"
rte = pd.read_csv(ROOT / "Activity/rmt_canpest/features/protein-related/rte.csv")
data = pd.read_csv(ROOT / "Activity/data.csv")
df = rte.merge(data[['ligand_id', 'SMILES', 'activity']], on='ligand_id').dropna(subset=['activity'])
y = df['activity'].astype(int).values
rcols = [c for c in rte.columns if c != 'ligand_id']
X = df[rcols].values
N, P = X.shape


def auc_cv(blocks, model_fn, n=5):
    skf = StratifiedKFold(n, shuffle=True, random_state=0); a = []
    for tr, te in skf.split(blocks[0], y):
        Xtr = np.hstack([b[tr] for b in blocks]); Xte = np.hstack([b[te] for b in blocks])
        sc = StandardScaler().fit(Xtr); m = model_fn().fit(sc.transform(Xtr), y[tr])
        a.append(roc_auc_score(y[te], m.predict_proba(sc.transform(Xte))[:, 1]))
    return float(np.mean(a))


# ---- structure features ----
names = [x[0] for x in D._descList]
calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)
S = []
for smi in df['SMILES']:
    m = Chem.MolFromSmiles(str(smi)); S.append(calc.CalcDescriptors(m) if m else [np.nan]*len(names))
S = np.array(S); S = np.nan_to_num(S[:, np.isfinite(S).all(0)])

# ===== Fig 1: MP spectrum (on non-constant descriptors; 239 of 390 are zero-variance) =====
keep = X.std(0, ddof=1) > 1e-9
Xnc = X[:, keep]; Pnc = Xnc.shape[1]
Z = (Xnc - Xnc.mean(0)) / (Xnc.std(0, ddof=1) + 1e-9)
ev = np.clip(np.linalg.eigvalsh((Z.T @ Z) / (N - 1))[::-1], 0, None)
q = Pnc / N; lam_p = (1 + np.sqrt(q))**2; lam_m = (1 - np.sqrt(q))**2
n_sig = int((ev > lam_p).sum()); n_red = int((ev < lam_m).sum()); n_bulk = Pnc - n_sig - n_red
var_sig = float(ev[:n_sig].sum() / ev.sum())
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.hist(ev, bins=70, color=ps.TEAL, alpha=0.85, edgecolor="white", lw=0.3)
ax.axvspan(lam_m, lam_p, color=ps.MUTED, alpha=0.18, label=f"MP noise band [{lam_m:.2f}, {lam_p:.2f}]")
ax.axvline(lam_p, color=ps.CLAY, ls="--", lw=1.5)
ax.set_yscale("log"); ax.set_xlabel("eigenvalue"); ax.set_ylabel("count")
ps.polish(ax, title=f"Spectral redundancy of residue-level docking ({Pnc} non-constant of {P})",
          subtitle=f"{n_sig} signal modes ({100*var_sig:.0f}% of variance); {n_bulk} bulk; {n_red} redundant")
ax.legend(); fig.tight_layout(); fig.savefig(FIGD / "pest_rte_mp_spectrum.png"); plt.close(fig)

# ===== Fig 2: eigenmodes target-localized (same non-constant columns as Fig 1) =====
import re
rcols_nc = [c for c, k in zip(rcols, keep) if k]
prot = [re.match(r"([A-Za-z0-9]+)_", c).group(1) for c in rcols_nc]
proteins = sorted(set(prot))
evals, evecs = np.linalg.eigh((Z.T @ Z) / (N - 1))
order = np.argsort(evals)[::-1]
K = 6
load = np.zeros((len(proteins), K))
for k in range(K):
    v = evecs[:, order[k]]**2
    for pi, pr in enumerate(proteins):
        load[pi, k] = v[np.array(prot) == pr].sum()
fig, ax = plt.subplots(figsize=(7.0, 4.4))
im = ax.imshow(load, aspect="auto", cmap=ps.CMAP_SEQ, vmin=0)
ax.set_xticks(range(K)); ax.set_xticklabels([f"mode {k+1}" for k in range(K)])
ax.set_yticks(range(len(proteins))); ax.set_yticklabels(proteins)
ax.set_title("Signal modes are target-localized", loc="left", fontweight="bold", color=ps.INK, pad=14)
ax.text(0.0, 1.015, "per-protein share of each leading eigenmode", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=10.5, color=ps.MUTED)
ax.tick_params(length=0, color=ps.HAIR)
for s in ax.spines.values(): s.set_visible(False)
ax.grid(False); cb = fig.colorbar(im, ax=ax, fraction=0.045, label="variance share"); cb.outline.set_visible(False)
fig.tight_layout(); fig.savefig(FIGD / "pest_rte_eigenmodes.png"); plt.close(fig)

# ===== Fig 3: residue-only vs structure AUC =====
hgb = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06)
auc_struct = auc_cv([S], hgb)
auc_rte = auc_cv([X], hgb)
svd = TruncatedSVD(50, random_state=0); Xd = svd.fit_transform(Z)
auc_rte_dn = auc_cv([Xd], hgb)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
labels = ["residue\n(raw)", "residue\n(denoised)", "structure"]
vals = [auc_rte, auc_rte_dn, auc_struct]
cols = [ps.CLAY, ps.SAND, ps.TEAL]
bb = ax.bar(range(3), vals, color=cols, edgecolor="white", width=0.62); ps.soft_bars(bb)
for i, v in enumerate(vals): ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontweight="bold", color=ps.INK)
ax.axhline(0.5, color=ps.MUTED, ls=":", lw=1)
ax.set_xticks(range(3)); ax.set_xticklabels(labels); ax.set_ylim(0.45, 1.0)
ax.set_ylabel("ROC-AUC (5-fold)")
ps.polish(ax, title="Residue docking alone vs structure")
fig.tight_layout(); fig.savefig(FIGD / "pest_residue_only.png"); plt.close(fig)

# ===== Fig 4: negative control, denoised-RTE increment over structure <= 0 =====
deltas = []
configs = []
for kdim in [5, 10, 20, 50, 100, 150]:
    sv = TruncatedSVD(min(kdim, Pnc - 1), random_state=0); Xk = sv.fit_transform(Z)
    for mname, mfn in [("HGB", hgb), ("HGB-deep", lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_depth=8))]:
        d = auc_cv([S, Xk], mfn) - auc_cv([S], mfn)
        deltas.append(d); configs.append(f"k={kdim}/{mname}")
deltas = np.array(deltas)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
xc = np.arange(len(deltas))
bn = ax.bar(xc, deltas, color=[ps.CLAY if d > 0 else ps.SLATE for d in deltas], edgecolor="white", width=0.7)
ps.soft_bars(bn)
ax.axhline(0, color=ps.HAIR, lw=1.1)
ax.set_xticks(xc); ax.set_xticklabels(configs, rotation=45, ha="right", fontsize=9)
ax.set_ylabel(r"$\Delta$ ROC-AUC vs structure")
ps.polish(ax, title="Adding denoised residue docking to structure",
          subtitle=f"{int((deltas<=0).sum())}/{len(deltas)} configurations $\\leq$ 0")
fig.tight_layout(); fig.savefig(FIGD / "pest_negative_control.png"); plt.close(fig)

summary = {"system": "System-1 pesticide RTE negative control",
           "inputs": ["Activity/rmt_canpest/features/protein-related/rte.csv", "Activity/data.csv"],
           "N_compounds": int(N), "P_total": int(P), "P_nonconstant": int(Pnc),
           "n_signal_modes": n_sig, "n_bulk": n_bulk, "n_redundant": n_red,
           "var_signal_pct": round(100*var_sig, 1),
           "auc_structure": round(auc_struct, 3), "auc_rte_raw": round(auc_rte, 3),
           "auc_rte_denoised": round(auc_rte_dn, 3),
           "negctrl_n_configs": int(len(deltas)),
           "negctrl_configs_le0": f"{int((deltas<=0).sum())}/{len(deltas)}",
           "negctrl_n_helps": int((deltas > 0).sum()),
           "per_config_delta_rocauc": {c: round(float(d), 4) for c, d in zip(configs, deltas)},
           "max_delta": round(float(deltas.max()), 4), "min_delta": round(float(deltas.min()), 4),
           "interpretation": (f"Denoised residue-level docking adds no out-of-fold increment over a structure "
                              f"baseline: {int((deltas<=0).sum())}/{len(deltas)} configurations give "
                              f"DeltaROC-AUC<=0 (max {float(deltas.max()):+.4f}); residue docking alone "
                              f"({auc_rte:.3f}) and denoised ({auc_rte_dn:.3f}) trail structure ({auc_struct:.3f}).")}
out_json = ROOT / "negative_results_paper/analysis/system1_negcontrol_summary.json"
out_json.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

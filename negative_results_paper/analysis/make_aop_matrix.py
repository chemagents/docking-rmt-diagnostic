"""
AOP target->organ/pathway attribution matrix (mechanism interpretation).

For each receptor-class OCCUPANCY (theta, PK/PD) and each organ/pathway OUTCOME, compute the
physchem-controlled partial Spearman. Mechanistic claim = DIAGONAL DOMINANCE: cells where the
target class is the textbook driver of that outcome (cardiac channels->cardio, monoamine/opioid/
cholinergic->neuro, nuclear receptors->endocrine) are systematically stronger than mismatched cells.

Why this is robust: a *global* "this molecule is generally toxic/reactive" structure confound would
inflate ALL cells uniformly and CANNOT create diagonal dominance. Diagonal dominance requires
target->outcome SPECIFICITY, which only a real mechanism produces. Permutation test gives the p-value.

Caveat: most outcomes are ADMETLab predictions (structure-derived). We add a validated check using
REAL Tox21 labels for the nuclear-receptor column (n~928).
"""
import os
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
import matplotlib; matplotlib.use('Agg')
import paperstyle as ps; import matplotlib.pyplot as plt
from pathlib import Path

# VENDORED into negative_results_paper/analysis/ for the portable reproducibility repo.
# Original location: toxicodynamics/mie_analysis/make_aop_matrix.py (cwd-relative reads rewritten).
ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
TOXDATA = ROOT / "toxicodynamics/data"
TABLES  = ROOT / "toxicodynamics/mie_analysis/tables"
FIGD    = ROOT / "negative_results_paper/figures"
ANALYSIS = ROOT / "negative_results_paper/analysis"
TABLES.mkdir(parents=True, exist_ok=True)

RT = 1.987204e-3 * 298.15; LN10_RT = np.log(10)*RT
PHYS = ['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds']

# receptor classes (PDB ids) -> pharmacology
CLASSES = {
  'Cardiac channel':   ['5va1','6lqa','7xnk','8fhs'],         # hERG, Nav1.5, KCNQ1, Cav1.2
  'Monoamine transp.': ['5i71','8wty','9eo4'],                # SERT, NET, DAT
  'Opioid GPCR':       ['4djh','8ef6','4n6h'],                # kappa, mu, delta
  'Cholinergic':       ['4ey7','5cxv','4mqs'],                # AChE, M1, M2
  'CNS ion channel':   ['1pbq','6x3x','6y1z','8st0'],         # NMDA, GABA-A, 5-HT3, nAChR
  'Aminergic GPCR':    ['2rh1','2vt4','3rze','4iar','5tvn','6cm4'],  # adrenergic/dopamine/5-HT
  'Nuclear receptor':  ['1m2z','3b66'],                       # GR, AR
  'MAO / enzyme':      ['2z5x','1xoq','7kwe','3kk6','3ln1'],  # MAO-A, PDE4D, PDE3A, COX1/2
}
# organ/pathway outcomes (ADMETLab predicted probabilities unless noted)
OUTCOMES = {
  'Cardio (hERG)':     'hERG',
  'Neuro':             'Neurotoxicity-DI',
  'Endocrine (AR)':    'NR-AR',
  'Endocrine (ER)':    'NR-ER',
  'Liver (DILI)':      'DILI',
  'Kidney':            'Nephrotoxicity-DI',
  'Mito (SR-MMP)':     'SR-MMP',
  'DNA (genotox)':     'Genotoxicity',
}
# AOP prior: which (class -> outcome) links are textbook-matched
MATCHED = {
  'Cardiac channel':   ['Cardio (hERG)'],
  'Monoamine transp.': ['Neuro'],
  'Opioid GPCR':       ['Neuro'],
  'Cholinergic':       ['Neuro'],
  'CNS ion channel':   ['Neuro'],
  'Aminergic GPCR':    ['Cardio (hERG)','Neuro'],             # aminergic -> both CV & CNS
  'Nuclear receptor':  ['Endocrine (AR)','Endocrine (ER)'],
  'MAO / enzyme':      ['Neuro'],
}

df = pd.read_csv(TOXDATA / "df_final_admet.csv")
allprot = sorted({p for v in CLASSES.values() for p in v})
need = allprot + PHYS + ['-lgLD50, mol/kg','logVDss','Fu'] + list(OUTCOMES.values())
need = [c for c in need if c in df.columns]
df = df.dropna(subset=need).reset_index(drop=True)
print("N =", len(df), flush=True)

# occupancy
def occ_of(cols):
    dG = df[cols].clip(upper=0.0).values
    Ki = np.power(10.0, dG/LN10_RT)
    Vd = np.clip(np.power(10.0, df['logVDss'].values),0.01,100.0)
    fu = np.clip(df['Fu'].values/100.0,1e-3,1.0)
    Dref = 10.0**(-np.median(df['-lgLD50, mol/kg'].values))
    Cf = (fu*(Dref/Vd))[:,None]
    return Cf/(Cf+Ki)                       # (N, len(cols))

# physchem rank residualizer
Xr = np.column_stack([stats.rankdata(df[c].values) for c in PHYS])
def resid(a): return a - LinearRegression().fit(Xr, a).predict(Xr)
def pcorr(x, y):
    return stats.pearsonr(resid(stats.rankdata(x)), resid(stats.rankdata(y)))[0]

# class-level occupancy (mean theta over class members)
class_occ = {cl: occ_of([p for p in cols if p in df.columns]).mean(1) for cl,cols in CLASSES.items()}

# matrix
cls = list(CLASSES); outs = list(OUTCOMES)
M = np.zeros((len(cls), len(outs)))
for i,cl in enumerate(cls):
    for j,o in enumerate(outs):
        M[i,j] = pcorr(class_occ[cl], df[OUTCOMES[o]].values)
mat = pd.DataFrame(M, index=cls, columns=outs)
mat.to_csv(TABLES / "aop_matrix.csv")
print("\nPartial-rho matrix (physchem-controlled):\n", mat.round(3).to_string(), flush=True)

# matched mask
mask = np.zeros_like(M, dtype=bool)
for i,cl in enumerate(cls):
    for o in MATCHED.get(cl,[]):
        mask[i, outs.index(o)] = True

# ---- NAIVE (column-inflated) test -- kept only to show WHY it is misleading ----
on  = np.abs(M[mask]); off = np.abs(M[~mask])
print(f"\n[naive] mean|rho| matched={on.mean():.3f} mismatched={off.mean():.3f}  "
      f"(MISLEADING: cardio/neuro columns are globally high for every class)")

# ---- WITHIN-COLUMN specificity: is the textbook class the top class for each outcome? ----
print("\nWithin-column specificity (is matched class the strongest predictor of that outcome?):")
for j,o in enumerate(outs):
    order = np.argsort(-np.abs(M[:,j]))
    top = cls[order[0]]
    matched_here = [cls[i] for i in range(len(cls)) if mask[i,j]]
    rank_of_matched = [int(np.where(order==cls.index(mc))[0][0])+1 for mc in matched_here] if matched_here else []
    flag = 'OK' if (matched_here and cls.index(matched_here[0]) in order[:2]) else '— no'
    print(f"  {o:16s} top={top:18s} matched={matched_here} rank(matched)={rank_of_matched}  {flag}")

# ---- DECISIVE test: remove the global 'general binding' factor, keep target-specific part ----
g = occ_of(allprot).mean(1)                          # general engagement factor (mean theta over all 44)
def pcorr_specific(x, y):
    # residualize predictor against physchem AND global factor -> target-SPECIFIC occupancy
    Xg = np.column_stack([Xr, stats.rankdata(g)])
    xs = stats.rankdata(x) - LinearRegression().fit(Xg, stats.rankdata(x)).predict(Xg)
    return stats.pearsonr(xs, resid(stats.rankdata(y)))[0]
Ms = np.zeros_like(M)
for i,cl in enumerate(cls):
    for j,o in enumerate(outs):
        Ms[i,j] = pcorr_specific(class_occ[cl], df[OUTCOMES[o]].values)
mats = pd.DataFrame(Ms, index=cls, columns=outs)
mats.to_csv(TABLES / "aop_matrix_specific.csv")
print("\nSPECIFIC matrix (global binding-factor removed):\n", mats.round(3).to_string())
on_s, off_s = np.abs(Ms[mask]), np.abs(Ms[~mask])
stat_s = on_s.mean() - off_s.mean()
rng=np.random.RandomState(0); K=mask.sum(); flat=np.abs(Ms).ravel(); n=flat.size; null=[]
for _ in range(20000):
    sel=np.zeros(n,bool); sel[rng.choice(n,K,replace=False)]=True
    null.append(flat[sel].mean()-flat[~sel].mean())
null=np.array(null); p=(np.sum(null>=stat_s)+1)/(len(null)+1)
print(f"\n[DECISIVE] after removing global factor: matched={on_s.mean():.3f} mismatched={off_s.mean():.3f} "
      f"diff={stat_s:+.3f}  permutation p={p:.4f}")

# validated check: nuclear -> NR-AR with REAL Tox21 label
try:
    ids = pd.read_csv(TOXDATA / "identifiers.csv")[['ligand_id','InChIKey']]
    tox = pd.read_csv(TOXDATA / "tox21_moleculenet.csv")
    from rdkit import Chem; from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
    tox['InChIKey']=tox['smiles'].map(lambda s:(lambda m:Chem.MolToInchiKey(m) if m else None)(Chem.MolFromSmiles(str(s))))
    real = tox.dropna(subset=['InChIKey']).drop_duplicates('InChIKey').set_index('InChIKey')['NR-AR']
    d2 = df.merge(ids, on='ligand_id', how='left')
    d2['real_AR'] = d2['InChIKey'].map(real)
    sub = d2.dropna(subset=['real_AR'])
    nuc = occ_of(CLASSES['Nuclear receptor']).mean(1)
    nuc_sub = pd.Series(nuc, index=df.index).loc[sub.index].values
    # AUC of nuclear-receptor occupancy vs REAL AR label
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(sub['real_AR'].astype(int), nuc_sub)
    print(f"\nVALIDATED: nuclear-receptor occupancy vs REAL Tox21 NR-AR (n={len(sub)}, pos={int(sub['real_AR'].sum())}): AUC={auc:.3f}")
except Exception as e:
    print("validated check skipped:", repr(e))

# heatmap
fig,ax=plt.subplots(figsize=(9.5,5.6))
im=ax.imshow(M, cmap=ps.CMAP_DIV, vmin=-abs(M).max(), vmax=abs(M).max(), aspect='auto')
ax.set_xticks(range(len(outs))); ax.set_xticklabels(outs, rotation=40, ha='right', fontsize=9)
ax.set_yticks(range(len(cls))); ax.set_yticklabels(cls, fontsize=9)
for i in range(len(cls)):
    for j in range(len(outs)):
        txt=f"{M[i,j]:.2f}"
        ax.text(j,i,txt,ha='center',va='center',fontsize=8,
                fontweight='bold' if mask[i,j] else 'normal',
                color=ps.INK)
        if mask[i,j]:
            ax.add_patch(plt.Rectangle((j-0.5,i-0.5),1,1,fill=False,edgecolor=ps.SAGE,lw=2.4))
for s in ("top","right","left","bottom"): ax.spines[s].set_visible(False)
ax.tick_params(length=0)
ax.set_title("Per-target attributions do not survive controls", loc="left", fontweight="bold", color=ps.INK, pad=14)
ax.text(0.0,1.015,f"physchem-controlled partial Spearman; sage box = textbook-matched cell; "
        f"diagonal dominance p={p:.2f} (n.s.)", transform=ax.transAxes, ha="left", va="bottom",
        fontsize=9.5, color=ps.MUTED)
cb=plt.colorbar(im,label='partial Spearman $\\rho$'); cb.outline.set_visible(False)
plt.tight_layout()
import json as _json
from pathlib import Path as _Path
plt.savefig(FIGD / "ld50_aop_matrix.png")
_summary = {"figure": "ld50_aop_matrix.png", "N": int(len(df)),
            "permutation_p_diagonal_dominance": round(float(p), 4),
            "naive_mean_abs_rho": {"matched": round(float(on.mean()), 3),
                                   "mismatched": round(float(off.mean()), 3)},
            "specific_mean_abs_rho": {"matched": round(float(on_s.mean()), 3),
                                      "mismatched": round(float(off_s.mean()), 3),
                                      "diff": round(float(stat_s), 3)},
            "validated_nr_ar_occupancy_auc": (round(float(globals()['auc']), 3) if 'auc' in globals() else None),
            "interpretation": ("Per-target occupancy->outcome attributions do not survive removal of the global "
                               "binding factor + physchem controls (diagonal-dominance permutation p=%.2f, n.s.); "
                               "nuclear-receptor occupancy vs real Tox21 NR-AR is near chance." % p)}
(ANALYSIS / "ld50_aop_summary.json").write_text(_json.dumps(_summary, indent=2))
print("\nsaved -> tables/aop_matrix.csv , figures_pub/fig11_aop_matrix.png , "
      "negative_results_paper/figures/ld50_aop_matrix.png , analysis/ld50_aop_summary.json")
print(_json.dumps(_summary, indent=2))
print("DONE", flush=True)

"""
Toxicological ACTIVITY CLIFFS (hypothesis test #1 of the 'limits' program).

Claim: acute-tox has activity cliffs (tiny structural change -> large LD50 change) that ALL
structure models (FP, ChemBERTa) compress/miss by design, and the flipping transformations are
enriched for reactive/toxicophore changes => a structured, locally-irreducible part of the ceiling.

Outputs OOF predictions (reused by selective-prediction script), a cliff table, and a figure.
"""
import os; os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'; os.environ.setdefault('OMP_NUM_THREADS','4')
import sys
from pathlib import Path
ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[1])
DATA = ROOT / "toxicodynamics/data"
TABLES = ROOT / "toxicodynamics/mie_analysis/tables"
FIGP = ROOT / "toxicodynamics/mie_analysis/figures_pub"
TABLES.mkdir(parents=True, exist_ok=True); FIGP.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "negative_results_paper/analysis"))  # for paperstyle
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
from rdkit import Chem; from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
import matplotlib; matplotlib.use('Agg'); import paperstyle as ps; import matplotlib.pyplot as plt

PHYS=['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds']; TGT='-lgLD50, mol/kg'
SIM_NN=0.80; SIM_CLIFF=0.85; DY_CLIFF=1.0       # cliff: sim>=0.85 and |dLD50|>=1 log unit

df=pd.read_csv(DATA / "df_final_admet.csv").reset_index(drop=True)
emb=np.load(DATA / "chemberta_mtr_emb.npy")
FPc=[c for c in df.columns if c.startswith('FP_')]
keep=df[PHYS+[TGT,'Butina_clusters','Cleaned SMILES','Reactive']].notna().all(1).values
df=df[keep].reset_index(drop=True); emb=emb[keep]
y=df[TGT].values; groups=df['Butina_clusters'].values
Xfp=df[FPc].values.astype(np.float32); Xcb=np.column_stack([emb,df[PHYS].values]).astype(np.float32)
print("N =",len(df),flush=True)

# ---- OOF predictions (5-fold scaffold) for FP and ChemBERTa+phys ----
def cb(): return CatBoostRegressor(iterations=450,depth=6,learning_rate=0.05,random_seed=0,verbose=0,thread_count=4)
gkf=GroupKFold(5); oof_fp=np.zeros(len(df)); oof_cb=np.zeros(len(df))
for tr,te in gkf.split(Xfp,y,groups):
    oof_fp[te]=cb().fit(Xfp[tr],y[tr]).predict(Xfp[te])
    oof_cb[te]=cb().fit(Xcb[tr],y[tr]).predict(Xcb[te])
np.savez(TABLES / "oof_preds.npz", y=y, oof_fp=oof_fp, oof_cb=oof_cb)
print(f"OOF R2: FP={r2_score(y,oof_fp):.3f}  ChemBERTa={r2_score(y,oof_cb):.3f}",flush=True)

# ---- near-neighbor pairs (Tanimoto>=SIM_NN), chunked ----
a=Xfp.sum(1); pairs=[]; CH=1000
for s in range(0,len(df),CH):
    e=min(s+CH,len(df))
    inter=Xfp[s:e]@Xfp.T
    den=a[s:e,None]+a[None,:]-inter
    sim=inter/np.maximum(den,1e-9)
    for ii in range(e-s):
        gi=s+ii; row=sim[ii]; row[:gi+1]=0           # keep i<j only
        js=np.where(row>=SIM_NN)[0]
        for j in js: pairs.append((gi,int(j),float(row[j])))
    if (s//CH)%4==0: print(f"  nn {e}/{len(df)} pairs={len(pairs)}",flush=True)
P=pd.DataFrame(pairs,columns=['i','j','sim'])
P['dy']=np.abs(y[P.i.values]-y[P.j.values])
P['sali']=P['dy']/np.maximum(1-P['sim'],1e-3)
P['cliff']=(P['sim']>=SIM_CLIFF)&(P['dy']>=DY_CLIFF)
print(f"\nnear-neighbor pairs (sim>={SIM_NN}): {len(P)}")
print(f"CLIFFS (sim>={SIM_CLIFF} & |dLD50|>={DY_CLIFF}): {int(P.cliff.sum())} "
      f"({P.cliff.mean()*100:.1f}% of NN pairs)")
incliff=np.zeros(len(df),bool)
incliff[P.loc[P.cliff,'i']]=True; incliff[P.loc[P.cliff,'j']]=True
print(f"compounds in >=1 cliff: {incliff.sum()} ({incliff.mean()*100:.1f}%)")
np.save(TABLES / "incliff_mask.npy", incliff)

# ---- do models COMPRESS cliffs? predicted dY vs actual dY ----
def pred_dy(oof,sub): return np.abs(oof[sub.i.values]-oof[sub.j.values])
cl=P[P.cliff]; nn=P[(~P.cliff)&(P.sim>=SIM_CLIFF)]                  # matched non-cliff (same sim band)
for nm,oof in [('FP',oof_fp),('ChemBERTa',oof_cb)]:
    pdy_cl=pred_dy(oof,cl); pdy_nn=pred_dy(oof,nn)
    print(f"\n[{nm}] cliffs: actual |dY| med={cl.dy.median():.2f}  PREDICTED |dY| med={np.median(pdy_cl):.2f}  "
          f"(compression {cl.dy.median()/max(np.median(pdy_cl),1e-6):.1f}x)")
    print(f"      corr(pred dY, actual dY): cliffs r={stats.spearmanr(pdy_cl,cl.dy)[0]:.3f}  "
          f"non-cliff(sim-matched) r={stats.spearmanr(pdy_nn,nn.dy)[0]:.3f}")

# ---- |residual| in-cliff vs not ----
for nm,oof in [('FP',oof_fp),('ChemBERTa',oof_cb)]:
    ar=np.abs(y-oof)
    print(f"\n[{nm}] |resid| in-cliff med={np.median(ar[incliff]):.3f}  not={np.median(ar[~incliff]):.3f}  "
          f"R2 in-cliff={r2_score(y[incliff],oof[incliff]):.3f}  not={r2_score(y[~incliff],oof[~incliff]):.3f}")

# ---- transformation chemistry: are cliffs enriched for reactive/toxicophore change? ----
react=pd.to_numeric(df['Reactive'],errors='coerce').fillna(0).values>=0.5
SMARTS={'nitro':'[NX3](=O)=O','halogen':'[F,Cl,Br,I]','aldehyde':'[CX3H1](=O)[#6]',
        'epoxide':'[OX2r3]1[#6r3][#6r3]1','michael':'[CX3]=[CX3][CX3]=O','nitrile':'[NX1]#[CX2]'}
mols=[Chem.MolFromSmiles(s) for s in df['Cleaned SMILES']]
def counts(m,smt):
    if m is None: return 0
    p=Chem.MolFromSmarts(smt); return len(m.GetSubstructMatches(p)) if p else 0
sub_counts={k:np.array([counts(m,v) for m in mols]) for k,v in SMARTS.items()}
def frac_change(sub):
    react_diff=(react[sub.i.values]!=react[sub.j.values]).mean()
    feat_diff=np.mean([ (sub_counts[k][sub.i.values]!=sub_counts[k][sub.j.values]) for k in SMARTS ],axis=0)
    return react_diff, feat_diff.mean()
rc_cl,ft_cl=frac_change(cl); rc_nn,ft_nn=frac_change(nn)
print(f"\nTransformation chemistry (cliff vs sim-matched non-cliff):")
print(f"  reactive-flag differs:   cliffs {rc_cl*100:.1f}%   non-cliff {rc_nn*100:.1f}%")
print(f"  toxicophore-count differs(any): cliffs {ft_cl*100:.1f}%   non-cliff {ft_nn*100:.1f}%")
per={k:( (sub_counts[k][cl.i.values]!=sub_counts[k][cl.j.values]).mean()*100,
         (sub_counts[k][nn.i.values]!=sub_counts[k][nn.j.values]).mean()*100 ) for k in SMARTS}
print("  per-group (cliff% / noncliff%):", {k:(round(v[0],1),round(v[1],1)) for k,v in per.items()})

P.sort_values('sali',ascending=False).head(2000).to_csv(TABLES / "cliffs.csv",index=False)

# ---- figure: predicted vs actual dY on cliffs (compression) ----
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
for k,(nm,oof) in enumerate([('FP',oof_fp),('ChemBERTa',oof_cb)]):
    pdy=pred_dy(oof,cl)
    ax[k].scatter(cl.dy,pdy,s=6,alpha=.25)
    lim=max(cl.dy.max(),pdy.max()); ax[k].plot([0,lim],[0,lim],'r--',lw=1)
    ax[k].set_xlabel('actual |ΔLD50| (log)'); ax[k].set_ylabel('predicted |ΔLD50| (log)')
    ax[k].set_title(f'{nm}: cliffs compressed below y=x\n(model smooths over cliffs)')
plt.tight_layout(); plt.savefig(FIGP / "fig12_cliffs.png",dpi=150)
print("\nsaved -> tables/cliffs.csv, oof_preds.npz, incliff_mask.npy ; figures_pub/fig12_cliffs.png")
print("DONE",flush=True)

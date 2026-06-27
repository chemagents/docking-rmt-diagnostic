"""
Selective prediction with MECHANISTIC abstention (hypothesis test #3).

Claim: a difficulty model on mechanism/applicability features (chemical-space isolation, reactivity,
CYP-substrate load) predicts WHERE the SOTA model errs; abstaining on the flagged compounds recovers
high accuracy on the retained set, and the abstained set is enriched for reactive / isolated / cliff
compounds. Demonstrates the ceiling is navigable via uncertainty, not just a flat wall.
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
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor
import matplotlib; matplotlib.use('Agg'); import paperstyle as ps; import matplotlib.pyplot as plt

PHYS=['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds']; TGT='-lgLD50, mol/kg'
CYP_SUB=['CYP1A2-sub','CYP2C19-sub','CYP2C9-sub','CYP2D6-sub','CYP3A4-sub','CYP2B6-sub']

df=pd.read_csv(DATA / "df_final_admet.csv").reset_index(drop=True)
FPc=[c for c in df.columns if c.startswith('FP_')]
keep=df[PHYS+[TGT,'Butina_clusters','Cleaned SMILES','Reactive']].notna().all(1).values
df=df[keep].reset_index(drop=True)
Z=np.load(TABLES / "oof_preds.npz"); y=Z['y']; oof=Z['oof_cb']
assert len(df)==len(y)
incliff=np.load(TABLES / "incliff_mask.npy")
groups=df['Butina_clusters'].values
absres=np.abs(y-oof)
print("N =",len(df),"  base OOF R2=%.3f"%r2_score(y,oof),flush=True)

# chemical-space isolation: max Tanimoto to any OTHER compound
Xfp=df[FPc].values.astype(np.float32); a=Xfp.sum(1); maxsim=np.zeros(len(df),np.float32); CH=1000
for s in range(0,len(df),CH):
    e=min(s+CH,len(df)); inter=Xfp[s:e]@Xfp.T; den=a[s:e,None]+a[None,:]-inter
    sim=inter/np.maximum(den,1e-9)
    for ii in range(e-s): sim[ii,s+ii]=0
    maxsim[s:e]=sim.max(1)
react=pd.to_numeric(df['Reactive'],errors='coerce').fillna(0).values
cyp=df[CYP_SUB].apply(pd.to_numeric,errors='coerce').fillna(0).mean(1).values

# cross-fitted difficulty model: predict |residual| from mechanism+AD features
Dfeat=np.column_stack([maxsim,react,cyp,df[PHYS].values]).astype(np.float32)
diff=np.zeros(len(df)); gkf=GroupKFold(5)
for tr,te in gkf.split(Dfeat,absres,groups):
    m=CatBoostRegressor(iterations=400,depth=5,learning_rate=0.05,random_seed=0,verbose=0,thread_count=4)
    m.fit(Dfeat[tr],absres[tr]); diff[te]=m.predict(Dfeat[te])
from scipy import stats
print("difficulty model: Spearman(pred-difficulty, true |resid|) = %.3f"%stats.spearmanr(diff,absres)[0],flush=True)

# accuracy-coverage: retain easiest fraction by various scores (higher score = abstain)
scores={'difficulty (mech+AD)':diff,'isolation (1-maxsim)':1-maxsim,'reactivity+CYP':react+cyp,
        'random':np.random.RandomState(0).rand(len(df)),'ORACLE |resid|':absres}
cov=np.linspace(0.3,1.0,15); curves={}
for nm,sc in scores.items():
    order=np.argsort(sc)                       # ascending: keep lowest-score (easiest) first
    r2s=[]
    for c in cov:
        k=int(c*len(df)); idx=order[:k]; r2s.append(r2_score(y[idx],oof[idx]))
    curves[nm]=r2s
print("\n=== accuracy@coverage (R2 on retained) ===")
print("  coverage:       "+ "  ".join(f"{c:.0%}" for c in [1.0,0.8,0.6,0.4]))
for nm in scores:
    vals=[curves[nm][np.argmin(np.abs(cov-c))] for c in [1.0,0.8,0.6,0.4]]
    print(f"  {nm:22s} "+"  ".join(f"{v:.3f}" for v in vals))

# composition of the abstained (worst 20% by difficulty) vs overall
worst=np.argsort(-diff)[:int(0.2*len(df))]
print("\n=== abstained set (worst 20% by difficulty) vs overall ===")
print(f"  reactive>=0.5:  {(react[worst]>=0.5).mean()*100:.1f}%  vs {(react>=0.5).mean()*100:.1f}%")
print(f"  in-cliff:       {incliff[worst].mean()*100:.1f}%  vs {incliff.mean()*100:.1f}%")
print(f"  median maxsim:  {np.median(maxsim[worst]):.3f}  vs {np.median(maxsim):.3f}")
print(f"  median |resid|: {np.median(absres[worst]):.3f}  vs {np.median(absres):.3f}")

plt.figure(figsize=(7,5))
for nm in scores:
    plt.plot(cov*100,curves[nm],marker='o',ms=3,label=nm)
plt.xlabel('coverage (% retained)'); plt.ylabel('R² on retained'); plt.legend(fontsize=8)
plt.title('Selective prediction: mechanistic abstention recovers accuracy'); plt.grid(alpha=.3)
plt.gca().invert_xaxis(); plt.tight_layout()
plt.savefig(FIGP / "fig13_selective.png",dpi=150)
pd.DataFrame({'coverage':cov,**curves}).to_csv(TABLES / "selective_curves.csv",index=False)
print("\nsaved -> tables/selective_curves.csv ; figures_pub/fig13_selective.png\nDONE",flush=True)

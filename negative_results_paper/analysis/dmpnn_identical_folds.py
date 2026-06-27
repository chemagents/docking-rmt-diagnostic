"""
Point 1: D-MPNN on IDENTICAL Butina folds (reviewer #3: no 'matched prior experiments').
Compact D-MPNN (reused verbatim from toxicodynamics/mie_analysis/make_dmpnn.py),
struct(graph) vs struct(graph)+dock47, on the same grouped folds (seed 0) used by
model_landscape_rigor.py. Reports per-fold R2 and the docking increment DeltaR2.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import r2_score
from rdkit import Chem
import torch, torch.nn as nn
torch.set_num_threads(max(1, os.cpu_count() - 1)); torch.manual_seed(0)

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
PROT = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
N_FOLDS = 5
EPOCHS = 30

df = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv").dropna(
    subset=PROT + ['-lgLD50, mol/kg', 'Cleaned SMILES']).reset_index(drop=True)
DG = df[PROT].clip(upper=0.0).values.astype(np.float32)
y = df['-lgLD50, mol/kg'].values.astype(np.float32)
groups = df['Butina_clusters'].values

AToms = [6,7,8,9,15,16,17,35,53]
def onek(v, allowed): return [int(v==a) for a in allowed] + [int(v not in allowed)]
def atom_f(a):
    return np.array(onek(a.GetAtomicNum(),AToms)+onek(a.GetTotalDegree(),[0,1,2,3,4,5])+
        onek(a.GetFormalCharge(),[-1,0,1])+onek(int(a.GetTotalNumHs()),[0,1,2,3,4])+
        onek(int(a.GetHybridization()),[2,3,4,5,6])+[int(a.GetIsAromatic()),int(a.IsInRing()),a.GetMass()*0.01],dtype=np.float32)
def bond_f(b):
    bt=b.GetBondType()
    return np.array([bt==Chem.BondType.SINGLE,bt==Chem.BondType.DOUBLE,bt==Chem.BondType.TRIPLE,
        bt==Chem.BondType.AROMATIC,b.GetIsConjugated(),b.IsInRing()],dtype=np.float32)
ADIM=len(atom_f(Chem.MolFromSmiles('CC').GetAtomWithIdx(0))); BDIM=6
def mol_graph(smi):
    m=Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms()==0: return None
    af=np.stack([atom_f(a) for a in m.GetAtoms()]); src=[];dst=[];ef=[]
    for b in m.GetBonds():
        i,j=b.GetBeginAtomIdx(),b.GetEndAtomIdx(); bf=bond_f(b)
        src+=[i,j]; dst+=[j,i]; ef+=[bf,bf]
    if len(src)==0: return af,np.zeros(0,dtype=int),np.zeros(0,dtype=int),np.zeros((0,BDIM),dtype=np.float32)
    return af,np.array(src),np.array(dst),np.stack(ef)
print("Featurizing...", flush=True)
graphs=[mol_graph(s) for s in df['Cleaned SMILES']]
ok=np.array([g is not None for g in graphs])
df=df[ok].reset_index(drop=True); y=y[ok]; DG=DG[ok]; groups=groups[ok]; graphs=[g for g,o in zip(graphs,ok) if o]
print(f"valid graphs {ok.sum()}/{len(ok)}", flush=True)

def batch(idxs):
    afs=[];src=[];dst=[];ef=[];rev=[];a2m=[];noff=0;eoff=0
    for mi,k in enumerate(idxs):
        af,s,d,e=graphs[k]; n=af.shape[0]; m=len(s); afs.append(af); a2m+=[mi]*n
        src.append(s+noff); dst.append(d+noff); ef.append(e)
        r=np.arange(m)+eoff; r[0::2]+=1; r[1::2]-=1; rev.append(r); noff+=n; eoff+=m
    return (torch.tensor(np.concatenate(afs)),torch.tensor(np.concatenate(src)),torch.tensor(np.concatenate(dst)),
            torch.tensor(np.concatenate(ef)),torch.tensor(np.concatenate(rev)),torch.tensor(a2m),len(idxs))

class DMPNN(nn.Module):
    def __init__(self,hidden=160,depth=3,extra=0,ffn=160,dropout=0.1):
        super().__init__(); self.depth=depth
        self.W_i=nn.Linear(ADIM+BDIM,hidden); self.W_h=nn.Linear(hidden,hidden)
        self.W_o=nn.Linear(ADIM+hidden,hidden); self.drop=nn.Dropout(dropout)
        self.ffn=nn.Sequential(nn.Linear(hidden+extra,ffn),nn.ReLU(),nn.Dropout(dropout),nn.Linear(ffn,1))
    def forward(self,af,s,d,e,rev,a2m,nmol,extra=None):
        h0=torch.relu(self.W_i(torch.cat([af[s],e],1))); h=h0
        for _ in range(self.depth-1):
            node=torch.zeros(af.shape[0],h.shape[1]); node.index_add_(0,d,h)
            m=node[s]-h[rev]; h=self.drop(torch.relu(h0+self.W_h(m)))
        node=torch.zeros(af.shape[0],h.shape[1]); node.index_add_(0,d,h)
        hv=torch.relu(self.W_o(torch.cat([af,node],1)))
        mol=torch.zeros(nmol,hv.shape[1]); mol.index_add_(0,a2m,hv)
        if extra is not None: mol=torch.cat([mol,extra],1)
        return self.ffn(mol).squeeze(1)

def train_eval(tr,te,EX,epochs,seed=0):
    torch.manual_seed(seed)
    gtr,gva=next(GroupShuffleSplit(1,test_size=0.12,random_state=seed).split(tr,groups=groups[tr]))
    trn,val=tr[gtr],tr[gva]; mu,sd=y[trn].mean(),y[trn].std()
    edim=0 if EX is None else EX.shape[1]
    if EX is not None: ex_mu,ex_sd=EX[trn].mean(0),EX[trn].std(0)+1e-6
    model=DMPNN(extra=edim); opt=torch.optim.Adam(model.parameters(),lr=1e-3,weight_decay=1e-5); lossf=nn.MSELoss(); bs=256
    def run(idxs,train=True):
        model.train(train); preds=[]; tot=0
        for i in range(0,len(idxs),bs):
            bi=idxs[i:i+bs]; af,s,d,e,rev,a2m,nm=batch(bi)
            ex=None if EX is None else torch.tensor(((EX[bi]-ex_mu)/ex_sd).astype(np.float32))
            out=model(af,s,d,e,rev,a2m,nm,ex)
            if train:
                tgt=torch.tensor(((y[bi]-mu)/sd).astype(np.float32)); loss=lossf(out,tgt)
                opt.zero_grad(); loss.backward(); opt.step(); tot+=loss.item()*len(bi)
            else: preds.append(out.detach().numpy()*sd+mu)
        return (tot/len(idxs)) if train else np.concatenate(preds)
    best=1e9; best_pred=None; patience=0
    for ep in range(epochs):
        np.random.RandomState(ep).shuffle(trn); run(trn,True)
        vp=run(val,False); vr=np.sqrt(((vp-y[val])**2).mean())
        if vr<best-1e-4: best=vr; patience=0; best_pred=run(te,False)
        else:
            patience+=1
            if patience>=6: break
    return r2_score(y[te],best_pred)

# identical grouped folds (seed 0), same scheme as model_landscape_rigor.grouped_folds
rng=np.random.default_rng(0); uniq=np.unique(groups); rng.shuffle(uniq)
fold_of={g:i%N_FOLDS for i,g in enumerate(uniq)}; fid=np.array([fold_of[g] for g in groups])
res={'struct':[],'struct+dock':[]}
for f in range(N_FOLDS):
    te=np.where(fid==f)[0]; tr=np.where(fid!=f)[0]
    r_s=train_eval(tr,te,None,EPOCHS,seed=0)
    r_d=train_eval(tr,te,DG,EPOCHS,seed=0)
    res['struct'].append(r_s); res['struct+dock'].append(r_d)
    print(f"fold {f}: struct={r_s:.4f} +dock={r_d:.4f} d={r_d-r_s:+.4f}", flush=True)

s=np.array(res['struct']); d=np.array(res['struct+dock']); delta=d-s
out={"model":"D-MPNN","n_folds":N_FOLDS,"epochs":EPOCHS,
     "R2_struct_mean":float(s.mean()),"R2_struct_sd":float(s.std()),
     "R2_struct_dock_mean":float(d.mean()),
     "dock_dR2_mean":float(delta.mean()),"dock_dR2_perfold":[float(x) for x in delta],
     "paired_t_p":float(stats.ttest_rel(d,s).pvalue)}
(OUTD/"dmpnn_identical_folds.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))

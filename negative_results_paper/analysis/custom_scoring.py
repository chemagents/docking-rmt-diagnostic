"""
'A scoring function tuned to the task': can a custom, supervised re-weighting of the
Vina terms beat the DEFAULT Vina score -- and does it recover usable specificity?
Clean self-contained test on the pesticide system (per-residue Vina term energies
RTE + real binary activity, same 3171 molecules).

Compare 5-fold CV ROC-AUC of:
  - default Vina score (best docking total)                    [no tuning]
  - task-tuned LINEAR scoring = logistic on 5 Vina term-totals [reweight the terms]
  - task-tuned residue scoring = HGB on 390 RTE features       [full pose detail]
  - molecular structure (RDKit2D)                              [reference ceiling]
If task-tuning gives only a small lift over default and stays far below structure,
a custom scoring function cannot extract specificity that is not in the poses.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from rdkit import Chem
from rdkit.ML.Descriptors import MoleculeDescriptors
from rdkit.Chem import Descriptors as D
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
TERMS = ['gauss1', 'gauss2', 'hydrophobic', 'repulsion', 'hbond']
DOCKCOLS = ['2imi', 'd8v7j0', '3rif', '8sfy', '8udb', '8v3d']


def cv_auc(Xparts, y, model_fn, n=5):
    skf = StratifiedKFold(n, shuffle=True, random_state=0)
    aucs = []
    for tr, te in skf.split(Xparts[0], y):
        preds = []
        m = model_fn()
        Xtr = np.hstack([x[tr] for x in Xparts]); Xte = np.hstack([x[te] for x in Xparts])
        sc = StandardScaler().fit(Xtr); m.fit(sc.transform(Xtr), y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(sc.transform(Xte))[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    rte = pd.read_csv(ROOT / "Activity/rmt_canpest/features/protein-related/rte.csv")
    data = pd.read_csv(ROOT / "Activity/data.csv")
    df = rte.merge(data[['ligand_id', 'SMILES', 'activity'] + DOCKCOLS], on='ligand_id', how='inner')
    df = df.dropna(subset=['activity']).reset_index(drop=True)
    y = df['activity'].astype(int).values
    rcols = [c for c in rte.columns if c != 'ligand_id']
    RTE = df[rcols].values
    # term-totals (5)
    TT = np.column_stack([df[[c for c in rcols if c.endswith(f"_e_{t}")]].sum(1) for t in TERMS])
    # default vina score = best (most negative) docking total across the 6 targets
    DK = df[DOCKCOLS].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    best_dock = DK.min(1).values
    out = {"N": int(len(df)), "n_active": int(y.sum())}

    # default Vina score (single feature) AUC -- more negative = more active
    out["default_vina_best_dock_AUC"] = float(roc_auc_score(y, -best_dock))
    out["default_vina_all6_AUC"] = cv_auc([DK.values], y, lambda: LogisticRegression(max_iter=500))[0]
    # task-tuned linear scoring on 5 term-totals
    out["tasktuned_linear_5terms_AUC"] = cv_auc([TT], y, lambda: LogisticRegression(max_iter=500))[0]
    # task-tuned residue scoring (full RTE, nonlinear)
    out["tasktuned_residue_RTE_AUC"] = cv_auc([RTE], y, lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06))[0]
    # structure reference
    names = [x[0] for x in D._descList]
    calc = MoleculeDescriptors.MolecularDescriptorCalculator(names)
    X = []
    for smi in df['SMILES']:
        m = Chem.MolFromSmiles(str(smi))
        X.append(calc.CalcDescriptors(m) if m else [np.nan]*len(names))
    X = np.array(X); X = np.nan_to_num(X[:, np.isfinite(X).all(0)])
    out["structure_RDKit2D_AUC"] = cv_auc([X], y, lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06))[0]
    # does task-tuned scoring add over structure?
    out["structure_plus_tasktuned_RTE_AUC"] = cv_auc([X, RTE], y, lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06))[0]

    out["lift_from_tasktuning_over_default"] = out["tasktuned_residue_RTE_AUC"] - out["default_vina_best_dock_AUC"]
    out["gap_to_structure"] = out["structure_RDKit2D_AUC"] - out["tasktuned_residue_RTE_AUC"]
    out["tasktuned_adds_over_structure"] = out["structure_plus_tasktuned_RTE_AUC"] - out["structure_RDKit2D_AUC"]
    (OUTD / "custom_scoring_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

"""
Point 2a: experimental Tox21 docking-vs-fingerprint, made rigorous.
Repeated (5x) stratified 5-fold CV with per-assay 95% CIs and a paired delta-AUC
(FP+dock minus FP). Mechanism-matched EXPERIMENTAL labels (928-compound overlap).
Answers reviewer #5: the docking null is not specific to the integrative LD50 endpoint.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
ASSAYS = ['NR-AR','NR-AR-LBD','NR-AhR','NR-Aromatase','NR-ER','NR-ER-LBD','NR-PPAR-gamma',
          'SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53']
PROT = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
N_SEEDS = 5


def ik(smi):
    m = Chem.MolFromSmiles(str(smi)); return Chem.MolToInchiKey(m) if m else None


def main():
    ids = pd.read_csv(ROOT / "toxicodynamics/data/identifiers.csv")
    fpcols = [c for c in pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv", nrows=1).columns if c.startswith('FP_')]
    adm = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv", usecols=['ligand_id'] + PROT + fpcols)
    adm = adm.merge(ids[['ligand_id', 'InChIKey']], on='ligand_id', how='left')

    tox = pd.read_csv(ROOT / "toxicodynamics/data/tox21_moleculenet.csv")
    tox['InChIKey'] = tox['smiles'].map(ik)
    tox = tox.dropna(subset=['InChIKey']).drop_duplicates('InChIKey')
    merged = adm.merge(tox.set_index('InChIKey')[ASSAYS], left_on='InChIKey', right_index=True, how='inner')
    print(f"overlap N={len(merged)}", flush=True)

    dock = merged[PROT].clip(upper=0.0).values
    Xfp = merged[fpcols].values.astype(np.float32)
    feats = {'dock': dock, 'fp': Xfp, 'fp+dock': np.hstack([Xfp, dock])}

    per_assay = {}
    all_dauc = []
    for a in ASSAYS:
        yb = merged[a].values
        mask = ~pd.isna(yb); yy = yb[mask].astype(int)
        if yy.sum() < 15 or (len(yy) - yy.sum()) < 15:
            continue
        Xs = {k: v[mask] for k, v in feats.items()}
        aucs = {k: [] for k in feats}
        for seed in range(N_SEEDS):
            skf = StratifiedKFold(5, shuffle=True, random_state=seed)
            for tr, te in skf.split(Xfp[mask], yy):
                for k, X in Xs.items():
                    m = CatBoostClassifier(iterations=250, depth=6, learning_rate=0.05,
                                           random_seed=0, verbose=0, thread_count=4).fit(X[tr], yy[tr])
                    aucs[k].append(roc_auc_score(yy[te], m.predict_proba(X[te])[:, 1]))
        dauc = np.array(aucs['fp+dock']) - np.array(aucs['fp'])
        all_dauc.append(dauc.mean())
        per_assay[a] = {
            "n": int(len(yy)), "pos": int(yy.sum()),
            "auc_dock": float(np.mean(aucs['dock'])),
            "auc_fp": float(np.mean(aucs['fp'])),
            "auc_fp_dock": float(np.mean(aucs['fp+dock'])),
            "dAUC_mean": float(dauc.mean()),
            "dAUC_ci95": [float(np.percentile(dauc, 2.5)), float(np.percentile(dauc, 97.5))],
        }
        print(f"{a:14s} n={len(yy):4d} pos={yy.sum():3d}  dock={per_assay[a]['auc_dock']:.3f} "
              f"fp={per_assay[a]['auc_fp']:.3f} fp+dock={per_assay[a]['auc_fp_dock']:.3f} "
              f"dAUC={per_assay[a]['dAUC_mean']:+.3f} {per_assay[a]['dAUC_ci95']}", flush=True)

    out = {"overlap_N": int(len(merged)), "n_assays": len(per_assay),
           "mean_dAUC_dock_over_fp": float(np.mean(all_dauc)),
           "mean_auc_dock": float(np.mean([v['auc_dock'] for v in per_assay.values()])),
           "mean_auc_fp": float(np.mean([v['auc_fp'] for v in per_assay.values()])),
           "n_assays_dAUC_ci_excludes_0": int(sum(1 for v in per_assay.values() if v['dAUC_ci95'][0] > 0 or v['dAUC_ci95'][1] < 0)),
           "per_assay": per_assay}
    (OUTD / "tox21_rigor_summary.json").write_text(json.dumps(out, indent=2))
    print("\nMEAN dAUC(dock over fp) =", out["mean_dAUC_dock_over_fp"],
          "| dock", out["mean_auc_dock"], "vs fp", out["mean_auc_fp"])


if __name__ == "__main__":
    main()

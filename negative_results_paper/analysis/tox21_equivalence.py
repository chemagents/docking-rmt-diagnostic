"""
Reviewer #6: make the Tox21 endpoint-matched test an EQUIVALENCE result, not a
'CI crosses zero so it fails' result. We add: (i) Bemis-Murcko SCAFFOLD-split CV
(not just stratified), (ii) TOST equivalence of the docking dAUC against a pre-specified
+/-0.03 AUC margin, per assay and pooled, (iii) Benjamini-Hochberg multiple-comparison
correction across the 12 assays, (iv) the honest framing that a non-significant gain is
absence of evidence, with equivalence quantifying how small any gain must be.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
from scipy import stats
from catboost import CatBoostClassifier

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
ASSAYS = ['NR-AR','NR-AR-LBD','NR-AhR','NR-Aromatase','NR-ER','NR-ER-LBD','NR-PPAR-gamma',
          'SR-ARE','SR-ATAD5','SR-HSE','SR-MMP','SR-p53']
PROT = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
MARGIN = 0.03   # pre-specified practical-equivalence margin on AUC


def ik(smi):
    m = Chem.MolFromSmiles(str(smi)); return Chem.MolToInchiKey(m) if m else None


def scaffold(smi):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(str(smi))
    except Exception:
        return str(smi)


def tost(d, margin):
    d = np.asarray(d); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n) + 1e-12
    p = max(stats.t.cdf((m - margin) / se, n - 1), stats.t.sf((m + margin) / se, n - 1))
    return float(m), [float(m - 1.96 * se), float(m + 1.96 * se)], float(p)


def bh(pvals):
    p = np.asarray(pvals); o = np.argsort(p); m = len(p); q = np.empty(m)
    for rank, i in enumerate(o, 1):
        q[i] = min(1.0, p[i] * m / rank)
    return q


def main():
    ids = pd.read_csv(ROOT / "toxicodynamics/data/identifiers.csv")
    fpcols = [c for c in pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv", nrows=1).columns if c.startswith('FP_')]
    adm = pd.read_csv(ROOT / "toxicodynamics/data/df_final_admet.csv", usecols=['ligand_id'] + PROT + fpcols)
    adm = adm.merge(ids[['ligand_id', 'InChIKey']], on='ligand_id', how='left')
    tox = pd.read_csv(ROOT / "toxicodynamics/data/tox21_moleculenet.csv")
    tox['InChIKey'] = tox['smiles'].map(ik)
    tox = tox.dropna(subset=['InChIKey']).drop_duplicates('InChIKey')
    merged = adm.merge(tox.set_index('InChIKey')[ASSAYS + ['smiles']], left_on='InChIKey', right_index=True, how='inner')
    merged['scaf'] = merged['smiles'].map(scaffold)
    print(f"overlap N={len(merged)}; unique scaffolds={merged['scaf'].nunique()}", flush=True)

    dock = merged[PROT].clip(upper=0.0).values
    Xfp = merged[fpcols].values.astype(np.float32)
    feats = {'fp': Xfp, 'fp+dock': np.hstack([Xfp, dock])}

    results = {}
    for split in ['scaffold', 'stratified']:
        per_assay = {}
        for a in ASSAYS:
            yb = merged[a].values; mask = ~pd.isna(yb); yy = yb[mask].astype(int)
            if yy.sum() < 15 or (len(yy) - yy.sum()) < 15:
                continue
            Xs = {k: v[mask] for k, v in feats.items()}; groups = merged['scaf'].values[mask]
            dauc = []
            n_rep = 3 if split == 'scaffold' else 5
            for seed in range(n_rep):
                if split == 'stratified':
                    splitter = StratifiedKFold(5, shuffle=True, random_state=seed).split(Xfp[mask], yy)
                else:
                    rng = np.random.default_rng(seed); gp = groups.copy()
                    # shuffle group->fold via relabeling for repeats
                    uniq = rng.permutation(np.unique(gp)); rank = {g: i for i, g in enumerate(uniq)}
                    gid = np.array([rank[g] for g in gp])
                    splitter = GroupKFold(5).split(Xfp[mask], yy, gid)
                for tr, te in splitter:
                    if yy[te].sum() == 0 or yy[te].sum() == len(te):
                        continue
                    au = {}
                    for k, X in Xs.items():
                        m = CatBoostClassifier(iterations=200, depth=6, learning_rate=0.05,
                                               random_seed=0, verbose=0, thread_count=4).fit(X[tr], yy[tr])
                        au[k] = roc_auc_score(yy[te], m.predict_proba(X[te])[:, 1])
                    dauc.append(au['fp+dock'] - au['fp'])
            mean, ci, p_tost = tost(dauc, MARGIN)
            p_gain = float(stats.ttest_1samp(dauc, 0).pvalue)
            per_assay[a] = {"n": int(len(yy)), "pos": int(yy.sum()), "dAUC_mean": mean,
                            "dAUC_ci95": ci, "tost_p_equiv": p_tost, "p_gain_vs0": p_gain}
            print(f"[{split}] {a:14s} dAUC={mean:+.3f} {('%.2f,%.2f'%tuple(ci))} TOSTp={p_tost:.2g}", flush=True)
        # BH across assays + pooled
        ps = [per_assay[a]['p_gain_vs0'] for a in per_assay]
        q = bh(ps)
        for a, qv in zip(per_assay, q):
            per_assay[a]['p_gain_BH'] = float(qv)
        means = [per_assay[a]['dAUC_mean'] for a in per_assay]
        pooled_mean, pooled_ci, pooled_tost = tost(means, MARGIN)
        results[split] = {"n_assays": len(per_assay),
                          "pooled_dAUC_mean": pooled_mean, "pooled_ci95": pooled_ci,
                          "pooled_tost_p_equiv_margin0.03": pooled_tost,
                          "n_assays_gain_after_BH": int(sum(per_assay[a]['p_gain_BH'] < 0.05 and per_assay[a]['dAUC_mean'] > 0 for a in per_assay)),
                          "per_assay": per_assay}
    out = {"overlap_N": int(len(merged)), "margin": MARGIN, "splits": results}
    (OUTD / "tox21_equivalence_summary.json").write_text(json.dumps(out, indent=2))
    for s in results:
        r = results[s]
        print(f"\n{s}: pooled dAUC {r['pooled_dAUC_mean']:+.4f} {r['pooled_ci95']} "
              f"TOST-equiv p={r['pooled_tost_p_equiv_margin0.03']:.2g}; assays with BH-sig gain: {r['n_assays_gain_after_BH']}")


if __name__ == "__main__":
    main()

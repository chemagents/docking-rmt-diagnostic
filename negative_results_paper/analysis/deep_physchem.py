"""
Maximally deep physico-chemistry, two parts.

(B) WHAT escapes the general axis? Each target's docking 'specificity' = variance of
    its column NOT explained by the general binding axis (1 - R^2(col ~ PC1)).
    Regress specificity on POCKET physico-chemistry (polarity, hydropathy, volume,
    charged-residue fraction). Hypothesis: polar/charged pockets (capable of specific
    H-bond/electrostatic contacts) carry the residual specificity; big hydrophobic
    pockets are pure general axis -- the pocket-level form of the term decomposition.

(C) WHAT are the ~10 dimensions of REAL binding? PCA of the experimental affinity
    fingerprint; interpret the leading components by target gene/family. If they are
    coherent target families (aminergic / opioid / ion-channel ...), real binding has
    interpretable target-resolved structure that docking flattens to one axis.
"""
import os, warnings, re; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
RESD = ROOT / "residue_matrices"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
POLAR = {'ARG','LYS','HIS','ASP','GLU','ASN','GLN','SER','THR','TYR','CYS','TRP'}
CHARGED = {'ARG','LYS','HIS','ASP','GLU'}


def pocket_polarity():
    """fraction of polar / charged residues in each target's pocket (from residue_matrix cols)."""
    rows = []
    name2pdb = {'9uwl': 'V1A'}
    for f in sorted(RESD.glob("*_residue_matrix.csv")):
        pdb = f.name.split("_residue_matrix")[0]
        pdb = name2pdb.get(pdb, pdb)
        cols = pd.read_csv(f, nrows=0).columns.drop('ligand_id', errors='ignore')
        res = []
        for c in cols:
            m = re.match(r".+?_([a-zA-Z]{3})\d+$", c)
            if m: res.append(m.group(1).upper())
        if not res: continue
        n = len(res)
        rows.append({'pdb': pdb, 'n_res': n,
                     'frac_polar': sum(r in POLAR for r in res)/n,
                     'frac_charged': sum(r in CHARGED for r in res)/n})
    return pd.DataFrame(rows)


def main():
    out = {}
    # ---------- Part B ----------
    df = pd.read_csv(ROOT / "df_final_v4.csv", usecols=DOCK)
    X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0); X = X.fillna(X.mean())
    Z = (X - X.mean()) / X.std(ddof=1)
    C = (Z.values.T @ Z.values) / (len(Z) - 1)
    ev, evec = np.linalg.eigh(C); pc1 = Z.values @ evec[:, -1]
    spec = {}
    for j, t in enumerate(DOCK):
        r = np.corrcoef(Z.values[:, j], pc1)[0, 1]
        spec[t] = float(1 - r**2)                 # unique (non-general-axis) variance fraction
    S = pd.DataFrame({'pdb': DOCK, 'specificity': [spec[t] for t in DOCK]})

    pk = pd.read_csv(ROOT / "toxicodynamics/data/44pockets_analysis.csv").rename(columns={'PDB': 'pdb'})
    pol = pocket_polarity()
    M = S.merge(pk, on='pdb', how='left').merge(pol, on='pdb', how='left').dropna()
    feats = ['volume', 'hydropathy', 'frac_polar', 'frac_charged', 'max_depth']
    feats = [f for f in feats if f in M.columns]
    Xp = (M[feats] - M[feats].mean()) / M[feats].std()
    lr = LinearRegression().fit(Xp.values, M['specificity'].values)
    out['B_pocket_specificity'] = {
        'n_targets': int(len(M)),
        'R2_specificity_on_pocket': float(lr.score(Xp.values, M['specificity'].values)),
        'coef': dict(zip(feats, [float(c) for c in lr.coef_])),
        'corr_specificity_vs': {f: float(np.corrcoef(M[f], M['specificity'])[0, 1]) for f in feats},
        'most_specific_targets': M.sort_values('specificity', ascending=False).head(6)[['pdb', 'specificity', 'frac_polar', 'hydropathy', 'volume']].to_dict('records'),
        'most_general_targets': M.sort_values('specificity').head(6)[['pdb', 'specificity', 'frac_polar', 'hydropathy', 'volume']].to_dict('records'),
    }

    # ---------- Part C ----------
    ann = pd.read_csv(ROOT / "Activity/admet_rmt_nw_ld50_standalone/data/receptor_panel_annotation_from_article.csv")
    g = ann.set_index('panel_col')[['gene', 'target_name', 'protein_class']].to_dict('index')
    long = pd.read_csv(OUTD / "chembl_affinity_long.csv")
    Mx = long.pivot_table(index='inchikey', columns='pdb', values='pchembl')
    dense = Mx[Mx.notna().sum(1) >= 8]
    dcols = [c for c in dense.columns if dense[c].notna().sum() >= 30]
    dense = dense[dcols].copy().fillna(dense[dcols].median())
    Zc = (dense - dense.mean()) / (dense.std() + 1e-9)
    Cc = (Zc.values.T @ Zc.values) / (len(Zc) - 1)
    evv, evcc = np.linalg.eigh(Cc); order = np.argsort(evv)[::-1]
    evv = evv[order]; evcc = evcc[:, order]
    comps = []
    for k in range(min(5, len(dcols))):
        load = evcc[:, k]
        top = np.argsort(-np.abs(load))[:6]
        comps.append({'PC': k + 1, 'var_frac': float(evv[k] / evv.sum()),
                      'top_targets': [{'pdb': dcols[i],
                                       'gene': g.get(dcols[i], {}).get('gene', '?'),
                                       'class': g.get(dcols[i], {}).get('protein_class', '?'),
                                       'loading': float(load[i])} for i in top]})
    out['C_experimental_dimensions'] = {'n_compounds': int(len(dense)), 'n_targets': len(dcols),
                                        'components': comps}
    (OUTD / "deep_physchem_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

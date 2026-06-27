"""
Reviewer #7: put bootstrap intervals on the Vina-vs-AutoDock4 agreement and be explicit
that this is a 48-compound robustness check, not a broad claim. Per-target Pearson
correlation between Vina and AD4 rescoring, bootstrapped over compounds.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
RNG = np.random.default_rng(0)
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']


def main():
    ad4 = pd.read_csv(OUTD / "ad4_full44_scores.csv")          # ligand_id,target,ad4
    v4 = pd.read_csv(ROOT / "df_final_v4.csv")
    vina = v4.melt(id_vars=['ligand_id'], value_vars=[d for d in DOCK if d in v4.columns],
                   var_name='target', value_name='vina')
    vina['vina'] = pd.to_numeric(vina['vina'], errors='coerce').clip(upper=0)
    m = ad4.merge(vina, on=['ligand_id', 'target']).dropna()
    # per-target correlation
    per = {}
    for t, gdf in m.groupby('target'):
        if len(gdf) >= 10 and gdf['ad4'].std() > 0 and gdf['vina'].std() > 0:
            per[t] = float(np.corrcoef(gdf['vina'], gdf['ad4'])[0, 1])
    vals = np.array(list(per.values()))
    n_cpd = int(m['ligand_id'].nunique())
    # bootstrap over compounds -> CI on the median per-target correlation
    ligs = m['ligand_id'].unique(); meds = []
    for _ in range(2000):
        pick = RNG.choice(ligs, len(ligs), replace=True)
        mb = m[m['ligand_id'].isin(pick)]
        cs = []
        for t, gdf in mb.groupby('target'):
            if len(gdf) >= 10 and gdf['ad4'].std() > 0 and gdf['vina'].std() > 0:
                cs.append(np.corrcoef(gdf['vina'], gdf['ad4'])[0, 1])
        if cs: meds.append(np.median(cs))
    out = {"n_compounds": n_cpd, "n_targets": len(per),
           "median_per_target_corr": round(float(np.median(vals)), 2),
           "median_corr_ci95": [round(float(np.percentile(meds, 2.5)), 2), round(float(np.percentile(meds, 97.5)), 2)],
           "frac_targets_corr_gt_0.5": round(float((vals > 0.5).mean()), 2),
           "range": [round(float(vals.min()), 2), round(float(vals.max()), 2)],
           "caveat": ("48-compound robustness check; the AD4 panel effective dimension is not reliably "
                      "estimable (N<P) and is not quoted. A broad 'collapse is a property of additive "
                      "scoring in general' claim would need a larger, full-spectrum AD4 matrix.")}
    (OUTD / "ad4_bootstrap_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

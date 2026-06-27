"""
B2: inverse-docking MIE target-fishing benchmark.
For compounds with a KNOWN active panel target (ChEMBL ground truth), does inverse
docking rank the true target near the top of its 44-score profile?
- raw rank: rank true target's docking among the 44 (more negative = rank 1).
- column-standardized rank: z-score each target across molecules first (removes the
  target-level general-affinity / pocket-size effect) -> tests genuine specificity.
Null: rank-percentile ~ Uniform[0,1] (mean 0.5). Target fishing works if mean << 0.5.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
RNG = np.random.default_rng(0)


def rank_pct_and_topk(score_matrix, true_idx):
    """score_matrix: (n, 44) where LOWER (more negative) = better binder.
    Returns rank-percentile (0=true target is best binder) and top-k hits."""
    n = len(true_idx)
    rp = np.empty(n); topk = {1: 0, 3: 0, 5: 0}
    ranks = np.empty(n)
    for i in range(n):
        order = np.argsort(score_matrix[i])         # ascending: best binder first
        rank = int(np.where(order == true_idx[i])[0][0])   # 0-based
        ranks[i] = rank + 1
        rp[i] = rank / (score_matrix.shape[1] - 1)
        for k in topk:
            if rank < k: topk[k] += 1
    return rp, {k: v / n for k, v in topk.items()}, ranks


def main():
    gt = pd.read_csv(OUTD / "mie_ground_truth.csv")
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    didx = {p: j for j, p in enumerate(DOCK)}
    Xall = df.set_index('ligand_id')[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    Xall = Xall.fillna(Xall.mean())

    gt = gt[gt['panel_pdb'].isin(DOCK) & gt['ligand_id'].isin(Xall.index)].drop_duplicates(['ligand_id', 'panel_pdb'])
    # one row per (compound,target); a compound may appear for multiple true targets
    lig = gt['ligand_id'].values
    true_idx = np.array([didx[p] for p in gt['panel_pdb'].values])
    Xraw = Xall.loc[lig].values
    out = {"n_pairs": int(len(gt)), "n_compounds": int(gt['ligand_id'].nunique()),
           "n_targets_represented": int(gt['panel_pdb'].nunique())}

    # (1) RAW docking ranking
    rp_raw, topk_raw, ranks_raw = rank_pct_and_topk(Xraw, true_idx)
    # (2) COLUMN-STANDARDIZED (remove target-level general affinity / pocket-size)
    Xz = (Xall - Xall.mean(0)) / Xall.std(0, ddof=1)
    Xzc = Xz.loc[lig].values
    rp_std, topk_std, ranks_std = rank_pct_and_topk(Xzc, true_idx)

    def summ(rp, topk, ranks):
        # one-sample test vs uniform mean 0.5 (target fishing => mean < 0.5)
        t = stats.ttest_1samp(rp, 0.5)
        return {"mean_rank_pct": float(rp.mean()), "median_rank_pct": float(np.median(rp)),
                "median_rank_of_true_target_out_of_44": float(np.median(ranks)),
                "top1": topk[1], "top3": topk[3], "top5": topk[5],
                "expected_top5_if_random": 5/44,
                "p_vs_uniform0.5": float(t.pvalue), "t_stat": float(t.statistic)}
    out["raw_docking"] = summ(rp_raw, topk_raw, ranks_raw)
    out["column_standardized"] = summ(rp_std, topk_std, ranks_std)

    # enrichment factor at top-5 (raw)
    out["enrichment_factor_top5_raw"] = float(topk_raw[5] / (5/44))
    out["enrichment_factor_top5_std"] = float(topk_std[5] / (5/44))

    # case-study sanity (known MoA compounds, if present)
    cases = {}
    for _, r in gt.iterrows():
        cases.setdefault(r['gene'], [])
    # report rank for a few notable genes
    for gene in ['ACHE', 'CNR1', 'CNR2', 'DRD2', 'CHRM1', 'SLC6A4']:
        sub = gt[gt['gene'] == gene]
        if len(sub):
            idxs = [didx[p] for p in sub['panel_pdb']]
            xr = Xall.loc[sub['ligand_id']].values
            rr = [int(np.where(np.argsort(xr[i]) == idxs[i])[0][0]) + 1 for i in range(len(sub))]
            cases[gene] = {"n": int(len(sub)), "median_rank_of_true_target": float(np.median(rr))}
    out["case_studies_by_gene"] = {k: v for k, v in cases.items() if isinstance(v, dict)}

    (OUTD / "mie_targetfishing_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

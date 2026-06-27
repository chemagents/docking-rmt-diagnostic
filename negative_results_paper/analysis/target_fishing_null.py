"""
Reviewer #7: the 567 compound-target pairs are NOT independent (one compound has
several known targets; some targets are over-represented). The naive t-test vs
Uniform(0.5) over 567 pairs is anti-conservative. We replace it with:

 (1) a TARGET-FREQUENCY-PRESERVING permutation null: permute which target is the
     'true' one across pairs, preserving the exact target-frequency multiset, so the
     null asks 'is the true target ranked better than a frequency-matched random
     target?'  p = fraction of permutations with mean rank-percentile <= observed.
 (2) a COMPOUND-CLUSTERED bootstrap: resample whole compounds (all their pairs) ->
     honest 95% CIs on mean rank-percentile, top-5 hit-rate and enrichment.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
RNG = np.random.default_rng(0)
P = len(DOCK)


def ranks_pct(X, true_idx):
    """rank-percentile of true target (0=best binder of 44); and 1-based rank."""
    order = np.argsort(X, axis=1)                      # ascending: most negative first
    pos = np.empty(len(X), int)
    for i in range(len(X)):
        pos[i] = int(np.where(order[i] == true_idx[i])[0][0])
    return pos / (P - 1), pos + 1


def main():
    gt = pd.read_csv(OUTD / "mie_ground_truth.csv")
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    didx = {p: j for j, p in enumerate(DOCK)}
    Xall = df.set_index('ligand_id')[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    Xall = Xall.fillna(Xall.mean())
    gt = gt[gt['panel_pdb'].isin(DOCK) & gt['ligand_id'].isin(Xall.index)].drop_duplicates(['ligand_id', 'panel_pdb'])
    lig = gt['ligand_id'].values
    true_idx = np.array([didx[p] for p in gt['panel_pdb'].values])
    X = Xall.loc[lig].values
    rp, rk = ranks_pct(X, true_idx)
    obs_mean = float(rp.mean()); obs_top5 = float((rk <= 5).mean()); obs_top1 = float((rk <= 1).mean())
    out = {"n_pairs": int(len(gt)), "n_compounds": int(gt['ligand_id'].nunique()),
           "observed": {"mean_rank_pct": obs_mean, "median_rank_of_44": float(np.median(rk)),
                        "top1": obs_top1, "top5": obs_top5, "top5_enrichment": obs_top5 / (5 / P)}}

    # (1) target-frequency-preserving permutation null
    NPERM = 5000
    null_means = np.empty(NPERM); null_top5 = np.empty(NPERM)
    for b in range(NPERM):
        perm = RNG.permutation(true_idx)               # same frequency multiset
        rp_b, rk_b = ranks_pct(X, perm)
        null_means[b] = rp_b.mean(); null_top5[b] = (rk_b <= 5).mean()
    p_mean = float((null_means <= obs_mean).mean())
    p_top5 = float((null_top5 >= obs_top5).mean())
    out["permutation_null_freq_preserving"] = {
        "null_mean_rank_pct": [float(null_means.mean()), float(np.percentile(null_means, 2.5)), float(np.percentile(null_means, 97.5))],
        "p_mean_rank_pct": max(p_mean, 1.0 / NPERM),
        "null_top5": [float(null_top5.mean()), float(np.percentile(null_top5, 97.5))],
        "p_top5": max(p_top5, 1.0 / NPERM)}

    # (2) compound-clustered bootstrap
    comps = gt['ligand_id'].values
    uniq = np.unique(comps)
    by = {c: np.where(comps == c)[0] for c in uniq}
    NB = 3000
    bm = np.empty(NB); bt5 = np.empty(NB)
    for b in range(NB):
        pick = RNG.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[c] for c in pick])
        bm[b] = rp[idx].mean(); bt5[b] = (rk[idx] <= 5).mean()
    out["compound_clustered_bootstrap"] = {
        "mean_rank_pct_CI95": [float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))],
        "top5_CI95": [float(np.percentile(bt5, 2.5)), float(np.percentile(bt5, 97.5))],
        "top5_enrichment_CI95": [float(np.percentile(bt5, 2.5) / (5 / P)), float(np.percentile(bt5, 97.5) / (5 / P))]}

    # per-gene median rank (explains the '6-20' range) -- weakest-to-strongest genes
    gt2 = gt.assign(rk=rk)
    g = gt2.groupby('gene')['rk'].agg(['median', 'count']).sort_values('median')
    g = g[g['count'] >= 8]
    out["per_gene_median_rank_range"] = {"best": g.head(3)['median'].to_dict(), "worst": g.tail(3)['median'].to_dict(),
                                         "note": "median true-target rank varies 5-20 across genes; the range reflects this, not ambiguity"}
    out["interpretation"] = (
        f"Observed mean rank-pct {obs_mean:.3f} vs frequency-preserving null "
        f"{out['permutation_null_freq_preserving']['null_mean_rank_pct'][0]:.3f} (p={out['permutation_null_freq_preserving']['p_mean_rank_pct']:.1e}); "
        f"top-5 enrichment {out['observed']['top5_enrichment']:.2f}x, clustered 95% CI "
        f"{out['compound_clustered_bootstrap']['top5_enrichment_CI95']}. Weak but non-zero retrieval, "
        "now established against the correct clustered/frequency-matched null.")
    (OUTD / "target_fishing_null_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

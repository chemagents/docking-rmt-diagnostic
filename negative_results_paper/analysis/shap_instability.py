"""
A2: per-target SHAP attributions on the docking panel are UNIDENTIFIABLE.
Because the panel is rank ~2 (collinear), the model can spread credit across
correlated targets arbitrarily. We show: (i) per-target SHAP rankings reshuffle
across folds (low Kendall tau); (ii) SHAP importance just tracks each target's
correlation with the general binding axis (not target-specific mechanism);
(iii) a 'collinear twin' (panel mean injected as a fake target) steals top rank.
Uses CatBoost exact tree SHAP.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kendalltau, spearmanr
from catboost import CatBoostRegressor, Pool

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
N_REPEATS, N_FOLDS = 3, 5


def grouped_folds(groups, n_folds, seed):
    rng = np.random.default_rng(seed); uniq = np.unique(groups); rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    fid = np.array([fold_of[g] for g in groups])
    return [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(n_folds)]


def main():
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors='coerce').values
    groups = df["Butina_clusters"].values
    X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    X = X.fillna(X.mean()).values
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    mean_dock = Z.mean(1)
    corr_with_mean = np.array([abs(np.corrcoef(Z[:, j], mean_dock)[0, 1]) for j in range(len(DOCK))])

    rankings = []   # per fold: array of mean|SHAP| per target
    for rep in range(N_REPEATS):
        for (tr, te) in grouped_folds(groups, N_FOLDS, rep):
            m = CatBoostRegressor(depth=6, iterations=300, learning_rate=0.05, verbose=0,
                                  random_seed=0, thread_count=4).fit(X[tr], y[tr])
            sv = m.get_feature_importance(Pool(X[te], y[te]), type='ShapValues')[:, :-1]  # drop bias
            rankings.append(np.abs(sv).mean(0))
    R = np.array(rankings)                     # (n_folds, 44) mean|SHAP|
    ranks = np.array([pd.Series(-r).rank().values for r in R])   # rank 1 = most important

    # (i) cross-fold ranking stability
    taus = []
    for i in range(len(ranks)):
        for j in range(i + 1, len(ranks)):
            taus.append(kendalltau(R[i], R[j]).correlation)
    # top-1 churn
    top1 = [DOCK[int(np.argmax(r))] for r in R]
    # per-target rank std
    rank_std = ranks.std(0)

    # (ii) does SHAP importance just track the general-binding axis?
    mean_imp = R.mean(0)
    rho_imp_vs_corrmean = float(spearmanr(mean_imp, corr_with_mean).correlation)

    # (iii) collinear-twin test: add panel-mean as a fake 45th 'target', see its rank
    Xtw = np.hstack([X, mean_dock[:, None] * X.std()])  # scaled twin
    twin_ranks = []
    for rep in range(2):
        for (tr, te) in grouped_folds(groups, N_FOLDS, rep):
            m = CatBoostRegressor(depth=6, iterations=300, learning_rate=0.05, verbose=0,
                                  random_seed=0, thread_count=4).fit(Xtw[tr], y[tr])
            sv = np.abs(m.get_feature_importance(Pool(Xtw[te], y[te]), type='ShapValues')[:, :-1]).mean(0)
            twin_ranks.append(int(pd.Series(-sv).rank().values[-1]))   # rank of the twin (last col)

    out = {
        "n_folds": len(R), "n_targets": len(DOCK),
        "mean_pairwise_kendall_tau": float(np.nanmean(taus)),
        "kendall_tau_ci": [float(np.nanpercentile(taus, 2.5)), float(np.nanpercentile(taus, 97.5))],
        "n_distinct_top1_targets": int(len(set(top1))),
        "top1_targets_seen": {str(k): int(v) for k, v in pd.Series(top1).value_counts().items()},
        "median_rank_std_per_target": float(np.median(rank_std)),
        "max_rank_std_per_target": float(rank_std.max()),
        "spearman_SHAPimportance_vs_corr_with_general_axis": rho_imp_vs_corrmean,
        "collinear_twin_median_rank_of_44plus1": float(np.median([int(t) for t in twin_ranks])),
        "interpretation": ("Low Kendall tau + many distinct top-1 targets => per-target SHAP "
                           "unidentifiable; high rho(SHAP, corr-with-mean) => SHAP tracks the "
                           "general binding axis; twin steals a top rank => credit is arbitrary."),
    }
    (OUTD / "shap_instability_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

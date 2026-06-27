"""
Point 3: strengthen the accuracy-ceiling claim with proper evidence.
(a) Learning curves: R2 vs training-set fraction (does accuracy saturate before full N?).
(b) Capacity sweep: R2 vs model capacity (does accuracy saturate w.r.t. capacity?).
(c) Empirical label-noise lower bound from near-duplicate pairs (Tanimoto>=0.99).
Carefully phrased: 'dataset-level ceiling not relieved by size or capacity', not 'universal'.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import r2_score
from catboost import CatBoostRegressor

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
PHYS = ['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds','volume']
N_FOLDS = 5
RNG = np.random.default_rng(0)


def grouped_folds(groups, n_folds, seed=0):
    rng = np.random.default_rng(seed); uniq = np.unique(groups); rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    fid = np.array([fold_of[g] for g in groups])
    return [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in range(n_folds)]


def cb(depth=6, iters=400):
    return CatBoostRegressor(depth=depth, iterations=iters, learning_rate=0.05,
                             l2_leaf_reg=3.0, verbose=0, random_seed=0, thread_count=4)


def main():
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    groups = df["Butina_clusters"].values
    fp = [f"FP_{i}" for i in range(2048)]
    X = np.hstack([df[fp].fillna(0).values.astype(np.float32),
                   df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)])
    folds = grouped_folds(groups, N_FOLDS, 0)
    out = {}

    # (a) learning curves
    fracs = [0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
    lc = {f"{fr}": [] for fr in fracs}
    for (tr, te) in folds:
        gtr = np.unique(groups[tr])
        for fr in fracs:
            k = max(1, int(len(gtr) * fr))
            keep = set(RNG.choice(gtr, k, replace=False))
            sub = tr[np.isin(groups[tr], list(keep))]
            m = cb().fit(X[sub], y[sub])
            lc[f"{fr}"].append(r2_score(y[te], m.predict(X[te])))
    out["learning_curve"] = {fr: {"R2_mean": float(np.mean(v)), "R2_sd": float(np.std(v))} for fr, v in lc.items()}

    # (b) capacity sweep
    caps = [(3, 400), (5, 400), (6, 600), (8, 600), (10, 800)]
    cap = {}
    for depth, iters in caps:
        rs = []
        for (tr, te) in folds:
            m = cb(depth, iters).fit(X[tr], y[tr]); rs.append(r2_score(y[te], m.predict(X[te])))
        cap[f"depth{depth}_it{iters}"] = {"R2_mean": float(np.mean(rs)), "R2_sd": float(np.std(rs))}
    out["capacity_sweep"] = cap

    # (c) label-noise lower bound from near-duplicate pairs
    cliffs_path = ROOT / "toxicodynamics/mie_analysis/tables/cliffs.csv"
    if cliffs_path.exists():
        c = pd.read_csv(cliffs_path)
        simcol = [x for x in c.columns if "tani" in x.lower() or x.lower() == "sim"][0]
        dcol = [x for x in c.columns if "ld50" in x.lower() or x.lower() in ("delta", "dy", "abs_delta")][0]
        near = c[c[simcol] >= 0.99]
        dd = np.abs(pd.to_numeric(near[dcol], errors="coerce").dropna().values)
        if len(dd) >= 20:
            rmse_pair = float(np.sqrt(np.mean(dd ** 2)))
            out["label_noise"] = {
                "n_pairs_sim_ge_0.99": int(len(dd)),
                "rmse_of_pair_deltaLD50": rmse_pair,
                "implied_aleatoric_sigma_log": rmse_pair / np.sqrt(2),
                "note": "sigma = pairwise RMSE / sqrt(2) assuming equal true value; cliff caveat applies.",
                "sim_col": simcol, "delta_col": dcol,
            }
    (OUTD / "ceiling_evidence_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

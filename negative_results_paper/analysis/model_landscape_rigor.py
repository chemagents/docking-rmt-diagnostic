"""
Workstream C: rigorous model-landscape negative result (reviewer #3).
Repeated structure-aware CV + 95% CIs + TOST equivalence test, identical folds
across models. Tests whether adding docking (whole-pocket 47) or residue-level
(SVD-200) improves a structure baseline, for XGBoost and HistGBR, on mouse-IV LD50.

TOST: declare 'practically equivalent to adding nothing' if the 90% CI of mean
delta-R2 lies within the pre-registered margin (+/- 0.02).
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import r2_score
from scipy import stats
import xgboost as xgb

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "df_final_v4.csv"
RESD = ROOT / "residue_matrices"
OUTD = ROOT / "negative_results_paper/analysis"

DOCK47 = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
          '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
          '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
          '8wty','8xvk','8yn3','9eo4','V1A','8pm6','6itm','9fzj']
PHYS = ['MW, g/mol','logP','volume','tpsa','hbd','hba','rotatable_bonds']
N_REPEATS = 5
N_FOLDS = 5
SVD_K = 200
MARGIN = 0.02   # pre-registered practical-equivalence margin on R^2


def lid_int(s):
    return s.str.replace("ligand_", "", regex=False).astype(int)


def grouped_folds(groups, n_folds, seed):
    """Assign unique groups to folds at random (seeded) -> different splits per repeat."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    rng.shuffle(uniq)
    fold_of_group = {g: i % n_folds for i, g in enumerate(uniq)}
    fold_id = np.array([fold_of_group[g] for g in groups])
    for f in range(n_folds):
        te = np.where(fold_id == f)[0]
        tr = np.where(fold_id != f)[0]
        yield tr, te


def models():
    return {
        "xgb": xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                                colsample_bytree=0.6, tree_method="hist", n_jobs=4, reg_lambda=1.0,
                                random_state=0),
        "hgb": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                             l2_regularization=1.0, random_state=0),
    }


def load_residue_pool(index):
    blocks = []
    for f in sorted(RESD.glob("*_residue_matrix.csv")):
        df = pd.read_csv(f)
        df = df.set_index(lid_int(df["ligand_id"])).drop(columns=["ligand_id"]).reindex(index)
        blocks.append(df.values.astype(np.float32))
    X = np.hstack(blocks)
    X = X[:, np.nanstd(X, axis=0) > 1e-9]
    return np.nan_to_num(X)


def tost(deltas, margin, test_frac=None):
    """Two one-sided t-tests for equivalence of mean(deltas) within +/- margin.
    If test_frac is given, use the Nadeau-Bengio corrected-resampled-t variance
    se^2 = (1/n + rho/(1-rho)) * var, rho=test_frac, to account for the dependence
    between overlapping repeated-CV folds (reviewer #2). Otherwise naive se=sd/sqrt(n)."""
    d = np.asarray(deltas); n = len(d); m = d.mean(); var = d.var(ddof=1)
    if test_frac is None:
        se = np.sqrt(var / n)
    else:
        se = np.sqrt((1.0 / n + test_frac / (1.0 - test_frac)) * var)
    t_lower = (m - (-margin)) / se   # H0: mean <= -margin
    t_upper = (m - margin) / se      # H0: mean >= +margin
    p_lower = stats.t.sf(t_lower, n - 1)     # P(T > t_lower)
    p_upper = stats.t.cdf(t_upper, n - 1)    # P(T < t_upper)
    p_tost = max(p_lower, p_upper)
    ci90 = [float(m - stats.t.ppf(0.95, n - 1) * se), float(m + stats.t.ppf(0.95, n - 1) * se)]
    return {"mean": float(m), "se": float(se), "ci90": ci90, "p_tost": float(p_tost),
            "equivalent_at_margin": bool(ci90[0] > -margin and ci90[1] < margin)}


def main():
    df = pd.read_csv(DATA)
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    groups = df["Butina_clusters"].values
    index = pd.Index(range(1, len(df) + 1))

    Xdock = df[DOCK47].apply(pd.to_numeric, errors="coerce").clip(upper=0)
    Xdock = Xdock.fillna(Xdock.mean()).values.astype(np.float32)
    Xphys = df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xfp = df[[f"FP_{i}" for i in range(2048)]].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])
    print("loading residues...", flush=True)
    Xres = load_residue_pool(index)
    print("residues:", Xres.shape, flush=True)

    rec = {m: {"struct": [], "dock": [], "res": []} for m in ["xgb", "hgb"]}
    for rep in range(N_REPEATS):
        for fi, (tr, te) in enumerate(grouped_folds(groups, N_FOLDS, seed=rep)):
            svd = TruncatedSVD(n_components=SVD_K, random_state=0)
            mu = Xres[tr].mean(0)
            Rtr = svd.fit_transform(Xres[tr] - mu); Rte = svd.transform(Xres[te] - mu)
            sets = {
                "struct": (Xstruct[tr], Xstruct[te]),
                "dock":   (np.hstack([Xstruct[tr], Xdock[tr]]), np.hstack([Xstruct[te], Xdock[te]])),
                "res":    (np.hstack([Xstruct[tr], Rtr]), np.hstack([Xstruct[te], Rte])),
            }
            for mname in ["xgb", "hgb"]:
                for sname, (Xtr, Xte) in sets.items():
                    mm = models()[mname].fit(Xtr, y[tr])
                    rec[mname][sname].append(float(r2_score(y[te], mm.predict(Xte))))
        print(f"repeat {rep} done", flush=True)

    tf = 1.0 / N_FOLDS   # test fraction per fold -> Nadeau-Bengio correction
    out = {"n_repeats": N_REPEATS, "n_folds": N_FOLDS, "margin": MARGIN,
           "stat_unit": "fold; CIs/TOST use Nadeau-Bengio corrected-resampled-t variance "
                        "(1/n + rho/(1-rho)), rho=test_frac=1/N_FOLDS, for dependent repeated-CV folds",
           "models": {}}
    folds_df = {"fold": list(range(N_REPEATS * N_FOLDS))}
    for mname in ["xgb", "hgb"]:
        s = np.array(rec[mname]["struct"]); d = np.array(rec[mname]["dock"]); r = np.array(rec[mname]["res"])
        folds_df[f"{mname}:struct"] = s; folds_df[f"{mname}:struct+dock47"] = d; folds_df[f"{mname}:struct+residueSVD"] = r
        out["models"][mname] = {
            "R2_struct_mean": float(s.mean()),
            "R2_struct_ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))],
            "dock_increment_TOST_naive": tost(d - s, MARGIN),
            "dock_increment_TOST_NadeauBengio": tost(d - s, MARGIN, test_frac=tf),
            "residue_increment_TOST_naive": tost(r - s, MARGIN),
            "residue_increment_TOST_NadeauBengio": tost(r - s, MARGIN, test_frac=tf),
        }
    pd.DataFrame(folds_df).to_csv(OUTD / "model_landscape_allfolds.csv", index=False)
    (OUTD / "model_landscape_rigor_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

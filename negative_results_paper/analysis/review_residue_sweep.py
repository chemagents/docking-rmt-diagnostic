"""
Reviewer comment (7): the residue-level negative control used a single 200-component
SVD budget, but the residue block has 384 above-noise modes; concluding that "more
components cannot rescue it" from one budget is not justified. We therefore sweep the
truncated-SVD budget k in {25,50,100,200,384} and test the increment of
structure+residueSVD over a structure-only baseline under Butina-cluster group CV.

Efficiency: fit one TruncatedSVD(384) per fold (leak-free, train-fit) and slice the
leading k components for the smaller budgets -- TruncatedSVD components are ordered, so
this is identical to refitting at each k for the leading directions.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
import xgboost as xgb

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "df_final_v4.csv"
RESD = ROOT / "residue_matrices"
OUTD = ROOT / "negative_results_paper/analysis"
PHYS = ['MW, g/mol', 'logP', 'volume', 'tpsa', 'hbd', 'hba', 'rotatable_bonds']
BUDGETS = [25, 50, 100, 200, 384]
NFOLDS = 5


def lid_int(s):
    return s.str.replace("ligand_", "", regex=False).astype(int)


def load_residue_pool(index):
    blocks = []
    for f in sorted(RESD.glob("*_residue_matrix.csv")):
        df = pd.read_csv(f)
        df = df.set_index(lid_int(df["ligand_id"])).drop(columns=["ligand_id"])
        df = df.reindex(index)
        blocks.append(df.values.astype(np.float32))
    X = np.hstack(blocks)
    sd = np.nanstd(X, axis=0)
    X = X[:, sd > 1e-9]
    return np.nan_to_num(X)


def xgbreg():
    return xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.6, tree_method="hist",
                            n_jobs=4, reg_lambda=1.0, random_state=0)


def main():
    df = pd.read_csv(DATA)
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    groups = df["Butina_clusters"].values
    idx = lid_int(df["ligand_id"]) if "ligand_id" in df.columns and df["ligand_id"].dtype == object \
        else pd.Index(range(1, len(df) + 1))
    Xphys = df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xfp = df[[f"FP_{i}" for i in range(2048)]].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])

    print("loading residue pool...", flush=True)
    res_index = idx if not isinstance(idx, pd.RangeIndex) else pd.Index(range(1, len(df) + 1))
    Xres = load_residue_pool(res_index)
    print("residue pool:", Xres.shape, flush=True)

    gkf = GroupKFold(n_splits=NFOLDS)
    base_r2, sweep_r2 = [], {k: [] for k in BUDGETS}
    for fold, (tr, te) in enumerate(gkf.split(Xstruct, y, groups)):
        print(f"fold {fold} ...", flush=True)
        # structure baseline
        m = xgbreg().fit(Xstruct[tr], y[tr])
        base_r2.append(r2_score(y[te], m.predict(Xstruct[te])))
        # one SVD(384) per fold, leak-free
        mu = Xres[tr].mean(0)
        svd = TruncatedSVD(n_components=max(BUDGETS), random_state=0)
        Rtr_full = svd.fit_transform(Xres[tr] - mu)
        Rte_full = svd.transform(Xres[te] - mu)
        for k in BUDGETS:
            Xtr = np.hstack([Xstruct[tr], Rtr_full[:, :k]])
            Xte = np.hstack([Xstruct[te], Rte_full[:, :k]])
            mk = xgbreg().fit(Xtr, y[tr])
            sweep_r2[k].append(r2_score(y[te], mk.predict(Xte)))

    base = np.array(base_r2)
    out = {"model": "XGBoost", "n_folds": NFOLDS, "budgets": BUDGETS,
           "R2_struct_mean": float(base.mean()), "R2_struct_perfold": base.tolist(),
           "residue_pool_cols": int(Xres.shape[1]), "sweep": {}}
    for k in BUDGETS:
        d = np.array(sweep_r2[k]) - base
        out["sweep"][k] = {"R2_mean": float(np.mean(sweep_r2[k])),
                           "dR2_mean": float(d.mean()),
                           "dR2_perfold": d.tolist(),
                           "n_pos_folds": int((d > 0).sum())}
    (OUTD / "review_residue_sweep_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

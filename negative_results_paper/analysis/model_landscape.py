"""
Model landscape: do ANY models (XGBoost, gradient boosting) extract predictive
signal from docking -- whole-pocket (47) OR residue-level (~7000 -> SVD) -- over
a structure baseline, for mouse-IV LD50? Butina-cluster group 5-fold on df_final_v4.

Answers reviewer/user question: "DMPNN + XGBoost etc. also don't help."
(DMPNN 0.53 and ChemBERTa 0.49 ceilings are cited from prior project results.)
"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import r2_score
import xgboost as xgb

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "df_final_v4.csv"
RESD = ROOT / "residue_matrices"
OUTD = ROOT / "negative_results_paper/analysis"

DOCK47 = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1',
          '3rze','4djh','4ey7','4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09',
          '5va1','6cm4','6kpf','6kux','6lqa','6pdj','6x3x','6y1z','7f8y','7kwe',
          '7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0','8wty',
          '8xvk','8yn3','9eo4','V1A','8pm6','6itm','9fzj']
PHYS = ['MW, g/mol','logP','volume','tpsa','hbd','hba','rotatable_bonds']
NFOLDS = 5
SVD_K = 200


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
    # drop constant columns
    sd = np.nanstd(X, axis=0)
    X = X[:, sd > 1e-9]
    X = np.nan_to_num(X)
    return X


def models():
    return {
        "xgb": xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.6, tree_method="hist",
                                n_jobs=4, reg_lambda=1.0, random_state=0),
        "hgb": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                             max_leaf_nodes=31, l2_regularization=1.0,
                                             random_state=0),
    }


def main():
    df = pd.read_csv(DATA)
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    groups = df["Butina_clusters"].values
    idx = lid_int(df["ligand_id"]) if "ligand_id" in df.columns and df["ligand_id"].dtype == object \
        else pd.Index(range(1, len(df) + 1))

    Xdock = df[DOCK47].apply(pd.to_numeric, errors="coerce").clip(upper=0)
    Xdock = Xdock.fillna(Xdock.mean()).values.astype(np.float32)
    Xphys = df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xfp = df[[f"FP_{i}" for i in range(2048)]].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])

    print("loading residue pool...", flush=True)
    # align residue index to df row order
    res_index = idx if not isinstance(idx, pd.RangeIndex) else pd.Index(range(1, len(df) + 1))
    Xres = load_residue_pool(res_index)
    print("residue pool:", Xres.shape, flush=True)

    gkf = GroupKFold(n_splits=NFOLDS)
    rows = []
    for k, (tr, te) in enumerate(gkf.split(Xstruct, y, groups)):
        # per-fold SVD of residues (leak-free)
        svd = TruncatedSVD(n_components=SVD_K, random_state=0)
        mu = Xres[tr].mean(0)
        Rtr = svd.fit_transform(Xres[tr] - mu)
        Rte = svd.transform(Xres[te] - mu)

        feats = {
            "struct": (Xstruct[tr], Xstruct[te]),
            "dock47_only": (Xdock[tr], Xdock[te]),
            "residueSVD_only": (Rtr, Rte),
            "struct+dock47": (np.hstack([Xstruct[tr], Xdock[tr]]), np.hstack([Xstruct[te], Xdock[te]])),
            "struct+residueSVD": (np.hstack([Xstruct[tr], Rtr]), np.hstack([Xstruct[te], Rte])),
            "struct+dock47+residueSVD": (np.hstack([Xstruct[tr], Xdock[tr], Rtr]),
                                          np.hstack([Xstruct[te], Xdock[te], Rte])),
        }
        rec = {"fold": k}
        for mname, m in models().items():
            for fname, (Xtr, Xte) in feats.items():
                mm = models()[mname]
                mm.fit(Xtr, y[tr])
                rec[f"{mname}:{fname}"] = float(r2_score(y[te], mm.predict(Xte)))
        rows.append(rec)
        print(f"fold {k}: "
              f"xgb struct={rec['xgb:struct']:.3f} +dock={rec['xgb:struct+dock47']:.3f} "
              f"+res={rec['xgb:struct+residueSVD']:.3f} | dock_only={rec['xgb:dock47_only']:.3f} "
              f"res_only={rec['xgb:residueSVD_only']:.3f}", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(OUTD / "model_landscape_folds.csv", index=False)
    summary = {}
    for c in R.columns:
        if c == "fold":
            continue
        summary[c] = {"mean": float(R[c].mean()), "std": float(R[c].std())}
    # deltas vs struct, per model
    for mname in ["xgb", "hgb"]:
        base = R[f"{mname}:struct"]
        for fname in ["struct+dock47", "struct+residueSVD", "struct+dock47+residueSVD"]:
            d = R[f"{mname}:{fname}"] - base
            summary[f"dR2_{mname}:{fname}"] = {
                "mean": float(d.mean()), "std": float(d.std()),
                "n_pos_folds": int((d > 0).sum()), "n_folds": NFOLDS}
    (OUTD / "model_landscape_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n==== SUMMARY ====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""
Reviewer round 2, comment (4): the no-increment result must be robust to model fusion.
Fixed tree hyperparameters might not be equally optimal for structure-only vs
structure+docking. We therefore add (a) LINEAR/PLS baselines that are far less sensitive
to feature-set dimensionality, with each feature set given its OWN regularization tuning
(a common alpha / n_components grid, selected per fold), and (b) pooled out-of-fold RMSE
and MAE (not only fold-wise mean R^2). If docking still adds nothing when each feature set
is independently tuned and under a linear model, the negative result is not a fusion
artifact.
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK47 = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
          '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
          '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
          '8wty','8xvk','8yn3','9eo4','V1A','8pm6','6itm','9fzj']
PHYS = ['MW, g/mol','logP','volume','tpsa','hbd','hba','rotatable_bonds']


def pls_cv_pred(Xtr, ytr, Xte, comps=(2, 5, 10, 20, 30)):
    """Pick n_components by a quick inner holdout, then predict test fold."""
    n = len(Xtr); cut = int(0.8 * n)
    best, bestrmse = comps[0], np.inf
    for c in comps:
        c = min(c, Xtr.shape[1])
        p = PLSRegression(n_components=c).fit(Xtr[:cut], ytr[:cut])
        rmse = mean_squared_error(ytr[cut:], p.predict(Xtr[cut:]).ravel()) ** 0.5
        if rmse < bestrmse: bestrmse, best = rmse, c
    return PLSRegression(n_components=min(best, Xtr.shape[1])).fit(Xtr, ytr).predict(Xte).ravel(), best


def main():
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    groups = df["Butina_clusters"].values
    Xphys = df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xfp = df[[f"FP_{i}" for i in range(2048)]].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xdock = df[DOCK47].apply(pd.to_numeric, errors="coerce").clip(upper=0)
    Xdock = Xdock.fillna(Xdock.mean()).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])

    alphas = np.logspace(-1, 4, 12)
    gkf = GroupKFold(5)
    # pooled out-of-fold predictions
    sets = {"struct": Xstruct, "struct+dock": np.hstack([Xstruct, Xdock])}
    res = {}
    MODELS = os.environ.get("FUSION_MODELS", "ridge,pls").split(",")
    for name, X in sets.items():
        for model in MODELS:
            oof = np.full(len(y), np.nan)
            chosen = []
            for tr, te in gkf.split(X, y, groups):
                mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-9
                Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
                if model == "ridge":
                    m = RidgeCV(alphas=alphas).fit(Xtr, y[tr])
                    oof[te] = m.predict(Xte); chosen.append(float(m.alpha_))
                else:
                    pred, c = pls_cv_pred(Xtr, y[tr], Xte)
                    oof[te] = pred; chosen.append(c)
            res[f"{name}:{model}"] = {
                "R2": float(r2_score(y, oof)),
                "RMSE": float(mean_squared_error(y, oof) ** 0.5),
                "MAE": float(mean_absolute_error(y, oof)),
                "chosen_hyperparam_per_fold": chosen}

    out = {"note": "pooled out-of-fold metrics under Butina group 5-fold; each feature set "
                   "tuned independently (RidgeCV alpha grid; PLS n_components inner-holdout).",
           "metrics": res}
    for model in MODELS:
        s = res[f"struct:{model}"]; sd = res[f"struct+dock:{model}"]
        out[f"increment_{model}"] = {
            "dR2": sd["R2"] - s["R2"], "dRMSE": sd["RMSE"] - s["RMSE"], "dMAE": sd["MAE"] - s["MAE"]}
    (OUTD / "review_fusion_rigor_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

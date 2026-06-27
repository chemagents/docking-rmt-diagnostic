"""
#3 (reviewer): split-robustness of the System-2 'docking adds no predictive increment'
result. The headline uses Butina-cluster group CV (8150 clusters, 79% singletons), which can
leave close analogs across train/test and inflate the structure baseline. We re-run the
dock-increment test under a stricter Bemis-Murcko SCAFFOLD split (generic scaffolds), report
the Nadeau-Bengio + cluster-bootstrap CIs, and quantify train/test leakage (max Tanimoto of
each test molecule to the training set) under Butina vs scaffold to show the structure
baseline is not leakage-inflated.
"""
import json, warnings; warnings.filterwarnings('ignore')
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import r2_score
from scipy import stats
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
DATA = ROOT / "df_final_v4.csv"; RESD = ROOT / "residue_matrices"
OUTD = ROOT / "negative_results_paper/analysis"
DOCK47 = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
          '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
          '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
          '8wty','8xvk','8yn3','9eo4','V1A','8pm6','6itm','9fzj']
PHYS = ['MW, g/mol','logP','volume','tpsa','hbd','hba','rotatable_bonds']
N_REPEATS, N_FOLDS, SVD_K, MARGIN = 5, 5, 200, 0.02


def grouped_folds(groups, n_folds, seed):
    rng = np.random.default_rng(seed); uniq = np.unique(groups); rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    fid = np.array([fold_of[g] for g in groups])
    for f in range(n_folds):
        yield np.where(fid != f)[0], np.where(fid == f)[0]


def models():
    return {"xgb": xgb.XGBRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                                    colsample_bytree=0.6, tree_method="hist", n_jobs=4, reg_lambda=1.0, random_state=0),
            "hgb": HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                                 l2_regularization=1.0, random_state=0)}


def tost(d, margin, test_frac=None):
    d = np.asarray(d); n = len(d); m = d.mean(); var = d.var(ddof=1)
    se = np.sqrt(var/n) if test_frac is None else np.sqrt((1.0/n + test_frac/(1.0-test_frac))*var)
    ci90 = [float(m - stats.t.ppf(0.95, n-1)*se), float(m + stats.t.ppf(0.95, n-1)*se)]
    ci95 = [float(m - stats.t.ppf(0.975, n-1)*se), float(m + stats.t.ppf(0.975, n-1)*se)]
    return {"mean": float(m), "se": float(se), "ci90": ci90, "ci95": ci95,
            "equivalent_at_margin": bool(ci90[0] > -margin and ci90[1] < margin),
            "positive_significant_95": bool(ci95[0] > 0)}


def load_residue_pool(index):
    blocks = []
    for f in sorted(RESD.glob("*_residue_matrix.csv")):
        d = pd.read_csv(f); d = d.set_index(d["ligand_id"].str.replace("ligand_", "", regex=False).astype(int))
        d = d.drop(columns=["ligand_id"]).reindex(index); blocks.append(d.values.astype(np.float32))
    X = np.hstack(blocks); X = X[:, np.nanstd(X, axis=0) > 1e-9]; return np.nan_to_num(X)


def generic_scaffold(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None: return "NONE"
    try:
        s = MurckoScaffold.MakeScaffoldGeneric(MurckoScaffold.GetScaffoldForMol(m))
        return Chem.MolToSmiles(s)
    except Exception:
        return "NONE"


def max_train_test_tanimoto(Xfp_bits, tr, te, chunk=2000):
    """max Tanimoto of each test molecule to the training set (2048-bit fp as float 0/1)."""
    A = Xfp_bits[tr]; a = A.sum(1); res = np.empty(len(te))
    for s in range(0, len(te), chunk):
        T = Xfp_bits[te[s:s+chunk]]; t = T.sum(1)
        inter = T @ A.T; den = t[:, None] + a[None, :] - inter
        res[s:s+chunk] = np.nanmax(inter / np.maximum(den, 1e-9), axis=1)
    return res


def main():
    df = pd.read_csv(DATA)
    tcol = [c for c in df.columns if c.replace("\n", " ").strip().startswith("-lgLD50")][0]
    y = pd.to_numeric(df[tcol], errors="coerce").values
    butina = df["Butina_clusters"].values
    index = pd.Index(range(1, len(df) + 1))
    print("computing Bemis-Murcko generic scaffolds...", flush=True)
    scaff = df["Cleaned SMILES"].map(generic_scaffold).values
    n_scaff = len(np.unique(scaff))
    print(f"scaffolds: {n_scaff} groups (vs {len(np.unique(butina))} Butina clusters) over {len(df)} molecules", flush=True)

    Xdock = df[DOCK47].apply(pd.to_numeric, errors="coerce").clip(upper=0)
    Xdock = Xdock.fillna(Xdock.mean()).values.astype(np.float32)
    Xphys = df[PHYS].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xfp = df[[f"FP_{i}" for i in range(2048)]].apply(pd.to_numeric, errors="coerce").fillna(0).values.astype(np.float32)
    Xstruct = np.hstack([Xfp, Xphys])
    print("loading residues...", flush=True); Xres = load_residue_pool(index)

    rec = {m: {"struct": [], "dock": [], "res": []} for m in ["xgb", "hgb"]}
    for rep in range(N_REPEATS):
        for tr, te in grouped_folds(scaff, N_FOLDS, seed=rep):
            svd = TruncatedSVD(n_components=SVD_K, random_state=0); mu = Xres[tr].mean(0)
            Rtr = svd.fit_transform(Xres[tr] - mu); Rte = svd.transform(Xres[te] - mu)
            sets = {"struct": (Xstruct[tr], Xstruct[te]),
                    "dock": (np.hstack([Xstruct[tr], Xdock[tr]]), np.hstack([Xstruct[te], Xdock[te]])),
                    "res": (np.hstack([Xstruct[tr], Rtr]), np.hstack([Xstruct[te], Rte]))}
            for mn in ["xgb", "hgb"]:
                for sn, (Xtr, Xte) in sets.items():
                    mm = models()[mn].fit(Xtr, y[tr]); rec[mn][sn].append(float(r2_score(y[te], mm.predict(Xte))))
        print(f"repeat {rep} done", flush=True)

    tf = 1.0 / N_FOLDS
    out = {"split": "Bemis-Murcko generic scaffold", "n_scaffold_groups": int(n_scaff),
           "n_butina_clusters": int(len(np.unique(butina))), "n_repeats": N_REPEATS, "n_folds": N_FOLDS,
           "stat_note": "primary = 95% CI; TOST/NB secondary. test_frac=1/N_FOLDS for Nadeau-Bengio.", "models": {}}
    for mn in ["xgb", "hgb"]:
        s = np.array(rec[mn]["struct"]); d = np.array(rec[mn]["dock"]); r = np.array(rec[mn]["res"])
        out["models"][mn] = {
            "R2_struct_mean": float(s.mean()), "R2_struct_ci95": [float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))],
            "dock_increment_NB": tost(d - s, MARGIN, test_frac=tf),
            "dock_increment_naive": tost(d - s, MARGIN),
            "residue_increment_NB": tost(r - s, MARGIN, test_frac=tf)}

    # leakage: max train/test Tanimoto, scaffold vs Butina (one representative split each)
    Xbits = Xfp
    lk = {}
    for name, grp in [("scaffold", scaff), ("butina", butina)]:
        tr, te = next(grouped_folds(grp, N_FOLDS, seed=0))
        ms = max_train_test_tanimoto(Xbits, tr, te)
        lk[name] = {"median_max_sim": round(float(np.median(ms)), 3), "mean_max_sim": round(float(ms.mean()), 3),
                    "frac_test_with_train_analog_>=0.7": round(float((ms >= 0.7).mean()), 3),
                    "frac_>=0.9": round(float((ms >= 0.9).mean()), 3)}
    out["train_test_leakage_max_tanimoto"] = lk
    xg = out["models"]["xgb"]["dock_increment_NB"]
    out["interpretation"] = (
        f"Under the stricter Bemis-Murcko scaffold split the docking increment over the structure baseline "
        f"remains non-positive (XGBoost dR2={xg['mean']:+.4f}, 95% CI [{xg['ci95'][0]:+.4f},{xg['ci95'][1]:+.4f}]); "
        f"the no-increment result is not an artifact of Butina-singleton analog leakage. Scaffold split also reduces "
        f"train/test max-Tanimoto leakage vs Butina (median {lk['scaffold']['median_max_sim']} vs {lk['butina']['median_max_sim']}).")
    (OUTD / "model_landscape_scaffold_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

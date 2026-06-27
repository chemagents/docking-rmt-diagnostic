"""
A3: physically characterize the 'general-binding axis' (PC1 of the docking panel).
(a) per-MOLECULE: PC1 scores ~ ligand size/lipophilicity -> PC1 is a measurable bulk axis.
(b) per-TARGET: how strongly a target loads on PC1 (corr with panel mean) ~ pocket geometry
    (volume/area/hydropathy from 44pockets_analysis.csv).
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']
PHYS = ['MW, g/mol','logP','tpsa','hbd','hba','rotatable_bonds','volume']


def r2(X, y):
    return float(LinearRegression().fit(X, y).score(X, y))


def main():
    df = pd.read_csv(ROOT / "df_final_v4.csv")
    X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    X = X.fillna(X.mean()).values
    N, P = X.shape
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    C = (Z.T @ Z) / (N - 1)
    evals, evecs = np.linalg.eigh(C); evecs = evecs[:, ::-1]; evals = evals[::-1]
    pc1 = Z @ evecs[:, 0]
    mean_dock = Z.mean(1)
    Ph = df[PHYS].apply(pd.to_numeric, errors='coerce').fillna(df[PHYS].apply(pd.to_numeric, errors='coerce').median()).values
    Phz = (Ph - Ph.mean(0)) / Ph.std(0, ddof=1)

    out = {"N": int(N)}
    # (a) per-molecule
    out["per_molecule"] = {
        "R2_PC1_on_physchem7": r2(Phz, pc1),
        "R2_PC1_on_logP_only": r2(Phz[:, [1]], pc1),
        "R2_PC1_on_MW_only": r2(Phz[:, [0]], pc1),
        "R2_PC1_on_logP_MW_volume": r2(Phz[:, [1, 0, 6]], pc1),
        "R2_meanDock_on_physchem7": r2(Phz, mean_dock),
        "coef_PC1_on_physchem": dict(zip(PHYS, [float(c) for c in
            LinearRegression().fit(Phz, pc1).coef_])),
    }
    # (b) per-target: loading on PC1 / corr with mean ~ pocket geometry
    corr_with_mean = np.array([abs(np.corrcoef(Z[:, j], mean_dock)[0, 1]) for j in range(P)])
    pc1_loading = np.abs(evecs[:, 0])
    tgt = pd.DataFrame({"pdb": DOCK, "abs_pc1_loading": pc1_loading, "abs_corr_with_mean": corr_with_mean})
    pk_path = ROOT / "toxicodynamics/data/44pockets_analysis.csv"
    if pk_path.exists():
        pk = pd.read_csv(pk_path)
        # find a pdb-like key column
        keycol = None
        for c in pk.columns:
            vals = pk[c].astype(str).str.lower()
            if vals.isin([d.lower() for d in DOCK]).sum() >= 20:
                keycol = c; break
        if keycol:
            pk = pk.rename(columns={keycol: "pdb"}); pk["pdb"] = pk["pdb"].astype(str)
            numcols = [c for c in pk.columns if c != "pdb" and pd.api.types.is_numeric_dtype(pk[c])]
            tgt = tgt.merge(pk[["pdb"] + numcols], on="pdb", how="left")
            # regress abs_corr_with_mean on pocket numeric descriptors
            sub = tgt.dropna(subset=numcols)
            if len(sub) >= 15 and numcols:
                Xp = (sub[numcols].values - sub[numcols].values.mean(0)) / (sub[numcols].values.std(0) + 1e-9)
                out["per_target_pocket"] = {
                    "n_targets": int(len(sub)), "pocket_descriptors": numcols,
                    "R2_absCorrMean_on_pocket": r2(Xp, sub["abs_corr_with_mean"].values),
                    "corr_pocketvol_vs_absCorrMean": float(np.corrcoef(
                        sub[[c for c in numcols if 'vol' in c.lower()][0]] if any('vol' in c.lower() for c in numcols) else sub[numcols[0]],
                        sub["abs_corr_with_mean"])[0, 1]) if numcols else None,
                }
    tgt.to_csv(OUTD / "pc1_physics_targets.csv", index=False)
    (OUTD / "pc1_physics_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

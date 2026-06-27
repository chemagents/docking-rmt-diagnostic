"""
Deeper physico-chemistry: WHY does docking collapse to rank ~2?
Hypothesis: a Vina-type docking score is essentially a MOLECULAR-SIZE functional
(vdW shape + hydrophobic burial scale with size/surface), so every target column is
~ the same size signal; the terms that could encode specificity (H-bond, polar) are
too weak to add dimensions.

Tests (on the LD50 44-docking panel):
 1. Is docking score a size functional? R^2(mean docking ~ size descriptors), and the
    per-heavy-atom slope. Per-target R^2 distribution.
 2. Ligand-efficiency normalization: divide each docking score by heavy-atom count
    (removes the size scaling). Does the panel effective rank rise?
 3. Size-residualized panel: regress out size descriptors per column, recompute rank.
 4. Contrast: is the EXPERIMENTAL affinity panel also a size functional? (it should be
    far less, explaining why real binding is rank ~9-10).
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, rdMolDescriptors
from rdkit import RDLogger; RDLogger.DisableLog('rdApp.*')

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
OUTD = ROOT / "negative_results_paper/analysis"
FIGD = ROOT / "negative_results_paper/figures"
DOCK = ['1m2z','1pbq','1xoq','2rh1','2vt4','2ydo','2z5x','3b66','3kk6','3ln1','3rze','4djh','4ey7',
        '4iar','4mqs','4n6h','5cxv','5i71','5tvn','5u09','5va1','6cm4','6kpf','6kux','6lqa','6pdj',
        '6x3x','6y1z','7f8y','7kwe','7ljd','7wc9','7xnk','7ym8','8e9y','8ef6','8fhs','8pjk','8st0',
        '8wty','8xvk','8yn3','9eo4','V1A']


def size_descriptors(smis):
    rows = []
    for s in smis:
        m = Chem.MolFromSmiles(str(s))
        if m is None:
            rows.append([np.nan]*7); continue
        rows.append([m.GetNumHeavyAtoms(), Descriptors.MolWt(m), rdMolDescriptors.CalcLabuteASA(m),
                     Descriptors.TPSA(m), Crippen.MolLogP(m), Descriptors.NumRotatableBonds(m),
                     rdMolDescriptors.CalcNumRings(m)])
    return pd.DataFrame(rows, columns=['HeavyAtoms', 'MW', 'LabuteASA', 'TPSA', 'clogP', 'RotB', 'Rings'])


def eff_rank_pc1(M):
    Z = (M - M.mean(0)) / (M.std(0, ddof=1) + 1e-9)
    C = (Z.values.T @ Z.values) / (len(M) - 1)
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)[::-1]
    return float(ev.sum()**2 / (ev**2).sum()), float(ev[0] / ev.sum())


def r2(X, y):
    return float(LinearRegression().fit(X, y).score(X, y))


def main():
    df = pd.read_csv(ROOT / "df_final_v4.csv", usecols=['ligand_id', 'Cleaned SMILES'] + DOCK)
    X = df[DOCK].apply(pd.to_numeric, errors='coerce').clip(upper=0)
    X = X.fillna(X.mean())
    print("computing RDKit size descriptors...", flush=True)
    S = size_descriptors(df['Cleaned SMILES'].values)
    keep = S.notna().all(1).values
    X = X[keep].reset_index(drop=True); S = S[keep].reset_index(drop=True)
    Sz = (S - S.mean()) / S.std()
    mean_dock = X.mean(1).values
    N = len(X)
    out = {"N": N}

    # 1. docking score as a size functional
    out["mean_docking_is_size"] = {
        "R2_on_7_size_descriptors": r2(Sz.values, mean_dock),
        "R2_on_HeavyAtoms_only": r2(Sz[['HeavyAtoms']].values, mean_dock),
        "R2_on_LabuteASA_only": r2(Sz[['LabuteASA']].values, mean_dock),
        "R2_on_clogP_only": r2(Sz[['clogP']].values, mean_dock),
        "kcal_per_heavy_atom": float(LinearRegression().fit(S[['HeavyAtoms']].values, mean_dock).coef_[0]),
        "pearson_meandock_heavyatoms": float(np.corrcoef(mean_dock, S['HeavyAtoms'])[0, 1]),
    }
    # per-target R^2 on size
    per_t = {t: r2(Sz.values, X[t].values) for t in DOCK}
    out["per_target_R2_size"] = {"median": float(np.median(list(per_t.values()))),
                                 "min": float(np.min(list(per_t.values()))),
                                 "max": float(np.max(list(per_t.values())))}

    # 2. ligand-efficiency normalization (remove size scaling)
    LE = X.div(S['HeavyAtoms'].values, axis=0)
    er_raw, pc_raw = eff_rank_pc1(X)
    er_le, pc_le = eff_rank_pc1(LE)
    # 3. size-residualized panel
    B = np.column_stack([np.ones(N), Sz.values])
    resid = X.values - B @ np.linalg.lstsq(B, X.values, rcond=None)[0]
    er_res, pc_res = eff_rank_pc1(pd.DataFrame(resid))
    out["effective_rank"] = {
        "raw_docking": {"eff_rank": er_raw, "pc1_frac": pc_raw},
        "ligand_efficiency_norm": {"eff_rank": er_le, "pc1_frac": pc_le},
        "size_residualized": {"eff_rank": er_res, "pc1_frac": pc_res},
        "interpretation": "if rank stays ~2 after removing size, the collapse is a deeper general "
                          "binding factor; if it rises, molecular size IS the dominant collapse axis."}
    (OUTD / "physchem_depth_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

    # figure: mean docking vs heavy atoms
    import matplotlib; matplotlib.use("Agg"); import paperstyle as ps; import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    ha = S['HeavyAtoms'].values
    ax.scatter(ha, mean_dock, s=5, alpha=0.16, color=ps.TEAL, edgecolor="none")
    lo = LinearRegression().fit(ha.reshape(-1, 1), mean_dock)
    xs = np.array([ha.min(), ha.max()])
    ax.plot(xs, lo.predict(xs.reshape(-1, 1)), color=ps.CLAY, lw=2.6,
            label=f"slope {lo.coef_[0]:.3f} kcal/mol per heavy atom\n$R^2$={out['mean_docking_is_size']['R2_on_HeavyAtoms_only']:.2f}")
    ax.set_xlabel("heavy-atom count"); ax.set_ylabel("mean docking score (44 targets)")
    ps.polish(ax, title="Docking's 'general binding axis' is molecular size")
    ax.legend(loc="lower right"); ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(FIGD / "docking_is_size.png", dpi=300)
    print("WROTE", FIGD / "docking_is_size.png")


if __name__ == "__main__":
    main()

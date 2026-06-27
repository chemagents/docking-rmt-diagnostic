"""
Phase C (free part): aggregation-invariance of the low-rank collapse.
From the per-residue energy matrices, build the 44-panel using DIFFERENT per-target
score definitions (sum = Vina total, mean, min=best-residue, top5-sum). If every
aggregation yields effective rank ~2 with PC1 = general axis, the redundancy is a
property of the binding representation, not of one score definition. (Complements the
planned real Vinardo/AD4 re-docking.)
"""
import os, warnings; warnings.filterwarnings('ignore'); os.environ['KMP_DUPLICATE_LIB_OK']='TRUE'
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
RESD = ROOT / "residue_matrices"
OUTD = ROOT / "negative_results_paper/analysis"


def lid_int(s):
    return s.str.replace("ligand_", "", regex=False).astype(int)


def eff_pc1(M):
    """M: N x P panel. Return effective rank + PC1 fraction of its correlation matrix."""
    sd = M.std(0, ddof=1); M = M[:, sd > 1e-9]
    Z = (M - M.mean(0)) / M.std(0, ddof=1)
    ev = np.linalg.eigvalsh((Z.T @ Z) / (len(M) - 1))[::-1]
    return float(ev.sum()**2 / (ev**2).sum()), float(ev[0] / ev.sum())


def main():
    files = sorted(RESD.glob("*_residue_matrix.csv"))
    aggs = {"sum_Vina_total": [], "mean": [], "min_best_residue": [], "top5_sum": []}
    index = None
    for f in files:
        df = pd.read_csv(f).set_index(lid_int(pd.read_csv(f, usecols=['ligand_id'])['ligand_id']))
        df = df.drop(columns=['ligand_id']).sort_index()
        if index is None: index = df.index
        df = df.reindex(index)
        V = df.values.astype(np.float64)
        aggs["sum_Vina_total"].append(np.nansum(V, 1))
        aggs["mean"].append(np.nanmean(V, 1))
        aggs["min_best_residue"].append(np.nanmin(V, 1))
        top5 = np.sort(V, 1)[:, :5]            # 5 most-negative (best) residues
        aggs["top5_sum"].append(np.nansum(top5, 1))

    panels = {k: np.nan_to_num(np.column_stack(v)) for k, v in aggs.items()}
    out = {"n_targets": len(files), "N": int(len(index)), "panels": {}}
    pc1_scores = {}
    for name, P in panels.items():
        er, pc1 = eff_pc1(P)
        out["panels"][name] = {"eff_rank": er, "pc1_frac": pc1}
        # PC1 score vector for cross-aggregation comparison
        Z = (P - P.mean(0)) / (P.std(0, ddof=1) + 1e-12)
        ev, evec = np.linalg.eigh((Z.T @ Z) / (len(P) - 1))
        pc1_scores[name] = Z @ evec[:, -1]
        print(f"{name:18s} eff_rank={er:.2f} PC1={100*pc1:.1f}%", flush=True)

    # cross-aggregation PC1 agreement (sign-agnostic)
    names = list(pc1_scores)
    cc = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            r = abs(np.corrcoef(pc1_scores[names[i]], pc1_scores[names[j]])[0, 1])
            cc[f"{names[i]}__vs__{names[j]}"] = float(r)
    out["cross_aggregation_PC1_abs_corr"] = cc
    out["min_cross_aggregation_PC1_corr"] = float(min(cc.values()))
    (OUTD / "rescore_invariance_free.json").write_text(json.dumps(out, indent=2))
    print("\nmin cross-aggregation PC1 |corr| =", out["min_cross_aggregation_PC1_corr"])
    print(json.dumps(out["panels"], indent=2))


if __name__ == "__main__":
    main()

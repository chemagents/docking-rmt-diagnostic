"""
Residue-level RMT on the acute-tox docking targets (residue_matrices/), the
direct analogue of the pesticide 390-RTE analysis. Per-protein spectra + a
pooled spectrum across all residues of all proteins.

Question: even at residue granularity (~thousands of features), is the docking
representation low-rank and target-delocalized (one general-binding factor)?
"""
import json, re
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DOCKING_RMT_ROOT") or Path(__file__).resolve().parents[2])
RESD = ROOT / "residue_matrices"
OUTD = ROOT / "negative_results_paper/analysis"
FIGD = ROOT / "negative_results_paper/figures"


def lid_int(s):
    return s.str.replace("ligand_", "", regex=False).astype(int)


def rmt_stats(Z, N):
    """Z is standardized (N x P). Return MP stats."""
    P = Z.shape[1]
    q = P / N
    lam_plus = (1 + np.sqrt(q)) ** 2
    lam_minus = (1 - np.sqrt(q)) ** 2
    C = (Z.T @ Z) / (N - 1)
    evals = np.linalg.eigvalsh(C)[::-1]
    total = evals.sum()
    return {
        "P": int(P), "q": float(q), "lambda_plus": float(lam_plus),
        "n_signal": int((evals > lam_plus).sum()),
        "n_below_minus": int((evals < lam_minus).sum()),
        "signal_var_frac": float(evals[evals > lam_plus].sum() / total),
        "pc1_frac": float(evals[0] / total),
        "eff_rank_PR": float(total**2 / (evals**2).sum()),
        "top5_eig": [float(v) for v in evals[:5]],
    }, evals


def standardize_drop_const(X):
    sd = X.std(axis=0, ddof=1)
    keep = sd > 1e-9
    Xk = X[:, keep]
    mu = Xk.mean(0); s = Xk.std(0, ddof=1)
    return (Xk - mu) / s, int(keep.sum()), int((~keep).sum())


def main():
    files = sorted(RESD.glob("*_residue_matrix.csv"))
    per_protein = []
    pooled_blocks = []
    pooled_index = None
    pooled_proteinids = []  # protein label per pooled column

    for f in files:
        pdb = f.name.split("_residue_matrix")[0]
        df = pd.read_csv(f)
        df = df.set_index(lid_int(df["ligand_id"])).drop(columns=["ligand_id"]).sort_index()
        N = len(df)
        Zk, nkeep, ndrop = standardize_drop_const(df.values.astype(np.float64))
        st, _ = rmt_stats(Zk, N)
        st.update({"protein": pdb, "n_residues_raw": df.shape[1],
                   "n_residues_kept": nkeep, "n_dropped_const": ndrop})
        per_protein.append(st)
        # collect for pooled (keep raw values, align later)
        if pooled_index is None:
            pooled_index = df.index
        df = df.reindex(pooled_index)
        pooled_blocks.append(df.values.astype(np.float32))
        pooled_proteinids += [pdb] * df.shape[1]
        print(f"{pdb}: residues={df.shape[1]} kept={nkeep} q={st['q']:.3f} "
              f"n_signal={st['n_signal']} eff_rank={st['eff_rank_PR']:.2f} pc1={st['pc1_frac']*100:.1f}%")

    pp = pd.DataFrame(per_protein)[
        ["protein", "n_residues_raw", "n_residues_kept", "q", "lambda_plus",
         "n_signal", "n_below_minus", "signal_var_frac", "pc1_frac", "eff_rank_PR"]]
    pp.to_csv(OUTD / "rmt_residue_per_protein.csv", index=False)

    # ---- pooled spectrum across ALL residues of ALL proteins ----
    Xpool = np.hstack(pooled_blocks)
    N = Xpool.shape[0]
    Zk, nkeep, ndrop = standardize_drop_const(Xpool)
    pooled, evals = rmt_stats(Zk, N)
    pooled.update({"N": int(N), "n_proteins": len(files),
                   "n_residues_total_raw": int(Xpool.shape[1]),
                   "n_residues_kept": nkeep})

    summary = {
        "pooled": pooled,
        "per_protein_n": len(files),
        "per_protein_median_eff_rank": float(pp["eff_rank_PR"].median()),
        "per_protein_median_n_signal": float(pp["n_signal"].median()),
        "per_protein_median_pc1_frac": float(pp["pc1_frac"].median()),
    }
    (OUTD / "rmt_residue_pooled_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n==== POOLED (all residues, all proteins) ====")
    print(json.dumps(summary, indent=2))

    # ---- figure: pooled MP spectrum ----
    import matplotlib
    matplotlib.use("Agg")
    import paperstyle as ps; import matplotlib.pyplot as plt
    total = evals.sum()
    lam_plus = pooled["lambda_plus"]
    q = pooled["q"]
    lam_minus = (1 - np.sqrt(q)) ** 2
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    a1.hist(evals[evals < 8], bins=120, color=ps.TEAL, edgecolor="none", alpha=0.85)
    a1.axvspan(lam_minus, lam_plus, color=ps.CLAY, alpha=0.16,
               label=f"MP band [{lam_minus:.2f}, {lam_plus:.2f}]")
    a1.axvline(lam_plus, color=ps.CLAY, lw=1.2, ls="--")
    a1.set_xlabel("eigenvalue $\\lambda$ (truncated at 8)")
    a1.set_ylabel("count")
    ps.polish(a1, title="Residue-level docking, pooled spectrum",
              subtitle=f"N={N}, P={pooled['n_residues_kept']} residues, q={q:.3f}")
    a1.annotate(f"{pooled['n_signal']} signal modes > $\\lambda_+$\n"
                f"({pooled['signal_var_frac']*100:.0f}% of variance)\n"
                f"effective rank = {pooled['eff_rank_PR']:.1f}",
                xy=(0.4, 0.6), xycoords="axes fraction", fontsize=9.5, color=ps.INK,
                bbox=dict(boxstyle="round,pad=0.5", fc="white", ec=ps.FAINT, lw=1))
    a1.legend(loc="upper right")
    a2.semilogy(np.arange(1, len(evals) + 1), evals, "-", color=ps.TEAL, lw=1.4)
    a2.axhline(lam_plus, color=ps.CLAY, ls="--", lw=1.2, label=f"$\\lambda_+$={lam_plus:.2f}")
    a2.set_xlabel("eigenvalue rank")
    a2.set_ylabel("eigenvalue (log)")
    a2.set_xlim(0, min(400, len(evals)))
    ps.polish(a2, title="Scree (top 400)")
    a2.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGD / "rmt_residue_pooled_spectrum.png", dpi=300)
    print("WROTE", FIGD / "rmt_residue_pooled_spectrum.png")


if __name__ == "__main__":
    main()
